/-
Verified post-emission in-place buffer reuse (`aliasInPlace`), mirroring `alias_in_place` in
`slinky/builder/optimizations.cc`:
rewrites eligible same-scope `Stmt.allocate B` nodes into `cloneBuffer B A` (identical dims)
or `cropBuffer B A` (sub-box dims) when a `callStmt` permits in-place execution
(`attrs.allowsInPlace`) and `A` (together with all its aliases) is dead after the call,
iterating to a fixed point for chains `A → B → C`.

Verified for both soundness (`aliasInPlace_sound_to_spec`) and completeness
(`aliasInPlace_complete`) via a 2-phase injective `AllocId`-renaming bisimulation without
modifying `Slinky/Correctness.lean` or `Slinky/Output/Semantics.lean`.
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
public import Slinky.Builder.Alias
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

/-! ### Section 2: Soundness-Only Refinement (`RefinesSound`), Canonical Spec Environment (`rtEnvSpec`) & `EvalStmtValid` -/

/-- Soundness half of `RuntimeOpEnv.Refines` (omitting `CallbackTotalOnValid`, which is never
    needed for `emitRawPipeline_sound`). Satisfied by both any `rtEnv.Refines` and `rtEnvSpec`. -/
structure RefinesSound (rtEnv : RuntimeOpEnv) (opEnv : OpEnv)
    (spec : PipelineSpec) : Prop where
  exprFns_eq : rtEnv.exprFns = opEnv.exprFns
  ops_refine :
    ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs,
      f.kind = .call opId scalarExprs attrs →
      ∃ (opSpec : OpSpec) (cb : RuntimeCallback),
        opEnv.ops opId = some opSpec ∧
        rtEnv.ops opId = some cb ∧
        CallbackMatchesSpec cb opSpec ∧
        (∀ (ρ : Env) (scalars : List Int),
          scalarExprs.mapM (evalPureInt opEnv.exprFns ρ) = .ok scalars →
          RespectsBounds opEnv.exprFns opSpec f ρ scalars) ∧
        (∀ minRank, attrs.minRank = some minRank → ShiftInvariantAbove minRank opSpec)

theorem refinesSound_of_refines {rtEnv : RuntimeOpEnv} {opEnv : OpEnv}
    {spec : PipelineSpec} (h : rtEnv.Refines opEnv spec) :
    RefinesSound rtEnv opEnv spec where
  exprFns_eq := h.exprFns_eq
  ops_refine := fun f hf opId scalarExprs attrs hk => by
    obtain ⟨opSpec, cb, h1, h2, h3, _, h5, h6⟩ := h.ops_refine f hf opId scalarExprs attrs hk
    exact ⟨opSpec, cb, h1, h2, h3, h5, h6⟩

/-- Postcondition of `CallbackMatchesSpec` packaged as a single `Prop`. -/
def CallbackPost (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h h' : Heap) : Prop :=
  (∀ (j : Nat) (ob : BufferVal),
    outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
    ∀ c : Coord, ob.ContainsCoord c →
      h'.readBuf ob c = opSpec scalars (inBufs.map (readMathBuf h)) j c) ∧
  (∀ (ob : BufferVal) (id : AllocId) (a : Alloc),
    ob ∈ outBufs → ob.backing = .alloc id → h.get? id = some a →
    ∃ a' : Alloc,
      h'.get? id = some a' ∧
      a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
      a'.storage = a.storage ∧ a'.alive = a.alive ∧
      ∀ key : Coord, ¬ CellInWrittenRegion outBufs id a.dims key →
        a'.cells key = a.cells key) ∧
  Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h h'

/-- Deterministic cell-update operator applying `opSpec` over every written cell of `outBufs`
    in live allocations of `h`. Uses `Classical.propDecidable` / `Classical.choose` only
    (standard Lean axioms). -/
noncomputable def applySpecWrites (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) : Heap :=
  let inMath := inBufs.map (readMathBuf h)
  ⟨(h.allocs.zipIdx).map fun (a, idx) =>
    if a.alive then
      let id : AllocId := ⟨idx⟩
      { a with
        cells := fun key =>
          letI := Classical.propDecidable
          if hw : ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord,
              outBufs[j]? = some ob ∧ ob.backing = .alloc id ∧
              ob.isEmpty = false ∧ ob.ContainsCoord c ∧
              foldCoord a.dims (ob.toAllocCoord c) = key then
            opSpec scalars inMath hw.choose hw.choose_spec.choose_spec.choose
          else
            a.cells key }
    else a⟩

/-- Canonical `AllocId`-invariant runtime callback induced by `opSpec`. -/
noncomputable def cbSpec (opSpec : OpSpec) : RuntimeCallback :=
  fun inBufs outBufs scalars h =>
    letI := Classical.propDecidable
    let h' := applySpecWrites opSpec inBufs outBufs scalars h
    if CallbackPost opSpec inBufs outBufs scalars h h' then .ok h'
    else .error (-1)

/-- Canonical specification `RuntimeOpEnv` used as the soundness target of `aliasInPlace`. -/
noncomputable def rtEnvSpec (opEnv : OpEnv) : RuntimeOpEnv :=
  { exprFns := opEnv.exprFns
    ops := fun opId => (opEnv.ops opId).map cbSpec }

theorem cbSpec_matchesSpec (opSpec : OpSpec) :
    CallbackMatchesSpec (cbSpec opSpec) opSpec := by
  intro inBufs outBufs scalars h h' hOk
  unfold cbSpec at hOk
  dsimp only at hOk
  split at hOk
  · rename_i hPost
    simp only [Except.ok.injEq] at hOk
    subst hOk; exact hPost
  · cases hOk

theorem rtEnvSpec_refinesSound {rtEnv : RuntimeOpEnv} {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound rtEnv opEnv spec) :
    RefinesSound (rtEnvSpec opEnv) opEnv spec where
  exprFns_eq := rfl
  ops_refine := fun f hf opId scalarExprs attrs hk => by
    obtain ⟨opSpec, _, hOp, _, _, hBnd, hSh⟩ := hRef.ops_refine f hf opId scalarExprs attrs hk
    refine ⟨opSpec, cbSpec opSpec, hOp, ?_, cbSpec_matchesSpec opSpec, hBnd, hSh⟩
    simp [rtEnvSpec, hOp]

theorem applySpecWrites_length (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) :
    (applySpecWrites opSpec inBufs outBufs scalars h).allocs.length = h.allocs.length := by
  simp [applySpecWrites]

theorem applySpecWrites_get? (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) (id : AllocId) :
    (applySpecWrites opSpec inBufs outBufs scalars h).get? id =
      (h.get? id).map fun a =>
        if a.alive then
          { a with
            cells := fun key =>
              letI := Classical.propDecidable
              if hw : ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord,
                  outBufs[j]? = some ob ∧ ob.backing = .alloc id ∧
                  ob.isEmpty = false ∧ ob.ContainsCoord c ∧
                  foldCoord a.dims (ob.toAllocCoord c) = key then
                opSpec scalars (inBufs.map (readMathBuf h)) hw.choose hw.choose_spec.choose_spec.choose
              else
                a.cells key }
        else a := by
  unfold applySpecWrites Heap.get?
  simp only [List.getElem?_map, List.getElem?_zipIdx]
  cases hG : h.allocs[id.id]? with
  | none => rfl
  | some a =>
    simp only [Nat.zero_add, Option.map_some]

/- Validated big-step evaluation relation carrying `ValidCallArgs` and `opSpec` definedness at
   every `callStmt`. Produced directly by `emitRawPipeline_complete` in `Soundness.lean` and
   preserved by `aliasInPlace_complete`. -/
mutual

inductive EvalStmtValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Stmt → EvalOutcome → Prop where
  | nop (env : Env) (st : RuntimeState) :
      EvalStmtValid opEnv spec rtEnv env st .nop (.ok st)
  | call_ok {env : Env} {st st₁ : RuntimeState} {opId : OpId}
      {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int}
      {cb : RuntimeCallback} {h' : Heap} :
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns (fun _ => true) env st scalarExprs = .ok (scalars, st₁) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars st₁.heap = .ok h' →
      (∃ f ∈ spec.funcs, ∃ se opSpec,
        f.kind = .call opId se attrs ∧
        opEnv.ops opId = some opSpec ∧
        ValidCallArgs f attrs inBufs outBufs st₁.heap ∧
        (∀ (j : Nat) (ob : BufferVal),
          outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
          ∀ c : Coord, ob.ContainsCoord c →
            (opSpec scalars (inBufs.map (readMathBuf st₁.heap)) j c).isSome)) →
      EvalStmtValid opEnv spec rtEnv env st (.callStmt opId inSyms outSyms scalarExprs attrs)
        (.ok { st₁ with heap := h' })
  | copy_ok {env : Env} {st st' : RuntimeState} {copyOpId : Option CopyOpId}
      {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
      {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} :
      env.lookupBuf src = some srcBuf →
      env.lookupBuf dst = some dstBuf →
      (match pad? with
        | none => padBuf? = none
        | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf? = .ok st' →
      EvalStmtValid opEnv spec rtEnv env st (.copyStmt copyOpId src srcX dst dstX pad?) (.ok st')
  | let_stmt {env env₁ : Env} {st st₁ : RuntimeState}
      {lets : List (Var × Expr)} {body : Stmt}
      {isClosure isConst : Bool} {maxSym : Option Nat} {out : EvalOutcome} :
      evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st₁) →
      EvalStmtValid opEnv spec rtEnv (applyLetEnv lets env₁ isClosure) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.letStmt lets body isClosure isConst maxSym) out
  | block {env : Env} {st : RuntimeState} {stmts : List Stmt} {out : EvalOutcome} :
      EvalStmtsValid opEnv spec rtEnv env st stmts out →
      EvalStmtValid opEnv spec rtEnv env st (.block stmts) out
  | loop {env : Env} {st st₁ st₂ st₃ : RuntimeState}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr}
      {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {out : EvalOutcome} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st maxWorkers = .ok (mw, st₁) →
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env st₁ bounds = .ok (iv, st₂) →
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st₂ stepE? 1 = .ok (step, st₃) →
      loopIters iv step = some iters →
      EvalLoopItersValid opEnv spec rtEnv env st₃ sym body iters out →
      EvalStmtValid opEnv spec rtEnv env st (.loop sym maxWorkers bounds stepE? body) out
  | allocate_ok {env : Env} {st st₁ st₂ : RuntimeState}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} {out : EvalOutcome} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf buf)) { st₂ with heap := hAlloc } body out →
      EvalStmtValid opEnv spec rtEnv env st (.allocate sym storage elemSizeE dimExprs body)
        (out.freeOnExit id)
  | makeBuffer_ok {env : Env} {st st₁ st₂ st₃ : RuntimeState}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} {out : EvalOutcome} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧
            baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf buf)) st₃ body out →
      EvalStmtValid opEnv spec rtEnv env st (.makeBuffer sym baseE? elemSizeE? dimExprs body) out
  | cloneBuffer {env : Env} {st : RuntimeState} {sym src : Var} {body : Stmt}
      {srcBuf : BufferVal} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf srcBuf.clone)) st body out →
      EvalStmtValid opEnv spec rtEnv env st (.cloneBuffer sym src body) out
  | cropBuffer {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {bounds : List IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.cropBuffer sym src bounds body) out
  | cropDim {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {iv : Interval} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds
        (srcBuf.dim dim).bounds = .ok (iv, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.cropDim sym src dim bounds body) out
  | sliceBuffer {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {atCoords : List (Option Expr)} {body : Stmt}
      {srcBuf : BufferVal} {vals : List (Option Int)} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords = .ok (vals, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.sliceBuffer sym src atCoords body) out
  | sliceDim {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {dim : Nat} {atCoord : Expr} {body : Stmt}
      {srcBuf : BufferVal} {atVal : Int} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord = .ok (atVal, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.sliceDim dim atVal))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.sliceDim sym src dim atCoord body) out
  | transpose {env : Env} {st : RuntimeState} {sym src : Var}
      {dims : List (Option Nat)} {body : Stmt}
      {srcBuf : BufferVal} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.transpose dims))) st body out →
      EvalStmtValid opEnv spec rtEnv env st (.transpose sym src dims body) out
  | check_ok {env : Env} {st st₁ : RuntimeState} {cond : Expr} {v : RuntimeVal} :
      evalExpr rtEnv.exprFns (fun _ => true) env st cond = .ok (v, st₁) →
      v.isTruthy = true →
      EvalStmtValid opEnv spec rtEnv env st (.check cond) (.ok st₁)

inductive EvalStmtsValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → List Stmt → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) :
      EvalStmtsValid opEnv spec rtEnv env st [] (.ok st)
  | cons_ok {env : Env} {st st₁ : RuntimeState} {s : Stmt} {rest : List Stmt} {out : EvalOutcome} :
      EvalStmtValid opEnv spec rtEnv env st s (.ok st₁) →
      EvalStmtsValid opEnv spec rtEnv env st₁ rest out →
      EvalStmtsValid opEnv spec rtEnv env st (s :: rest) out

inductive EvalLoopItersValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Var → Stmt → List Int → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) (sym : Var) (body : Stmt) :
      EvalLoopItersValid opEnv spec rtEnv env st sym body [] (.ok st)
  | cons_ok {env : Env} {st st₁ : RuntimeState} {sym : Var} {body : Stmt}
      {i : Int} {rest : List Int} {out : EvalOutcome} :
      EvalStmtValid opEnv spec rtEnv (env.set sym (.int i)) st body (.ok st₁) →
      EvalLoopItersValid opEnv spec rtEnv env st₁ sym body rest out →
      EvalLoopItersValid opEnv spec rtEnv env st sym body (i :: rest) out

end

mutual

theorem EvalStmtValid.toEvalStmt {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {s : Stmt} {out : EvalOutcome} :
    EvalStmtValid opEnv spec rtEnv env st s out → EvalStmt rtEnv env st s out
  | .nop env st => .nop env st
  | .call_ok h1 h2 h3 h4 h5 _ => .call_ok h1 h2 h3 h4 h5
  | .copy_ok h1 h2 h3 h4 => .copy_ok h1 h2 h3 h4
  | .let_stmt h1 h2 => .let_stmt h1 h2.toEvalStmt
  | .block h => .block h.toEvalStmts
  | .loop h1 h2 h3 h4 h5 => .loop h1 h2 h3 h4 h5.toEvalLoopIters
  | .allocate_ok h1 h2 h3 h4 h5 h6 => .allocate_ok h1 h2 h3 h4 h5 h6.toEvalStmt
  | .makeBuffer_ok h1 h2 h3 h4 h5 h6 => .makeBuffer_ok h1 h2 h3 h4 h5 h6.toEvalStmt
  | .cloneBuffer h1 h2 => .cloneBuffer h1 h2.toEvalStmt
  | .cropBuffer h1 h2 h3 => .cropBuffer h1 h2 h3.toEvalStmt
  | .cropDim h1 h2 h3 => .cropDim h1 h2 h3.toEvalStmt
  | .sliceBuffer h1 h2 h3 => .sliceBuffer h1 h2 h3.toEvalStmt
  | .sliceDim h1 h2 h3 => .sliceDim h1 h2 h3.toEvalStmt
  | .transpose h1 h2 => .transpose h1 h2.toEvalStmt
  | .check_ok h1 h2 => .check_pass h1 h2

theorem EvalStmtsValid.toEvalStmts {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {ss : List Stmt} {out : EvalOutcome} :
    EvalStmtsValid opEnv spec rtEnv env st ss out → EvalStmts rtEnv env st ss out
  | .nil env st => .nil env st
  | .cons_ok h1 h2 => .cons_ok h1.toEvalStmt h2.toEvalStmts

theorem EvalLoopItersValid.toEvalLoopIters {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {sym : Var} {body : Stmt} {iters : List Int} {out : EvalOutcome} :
    EvalLoopItersValid opEnv spec rtEnv env st sym body iters out →
    EvalLoopIters rtEnv env st sym body iters out
  | .nil env st sym body => .nil env st sym body
  | .cons_ok h1 h2 => .cons_ok h1.toEvalStmt h2.toEvalLoopIters

end

/-! ### Section 3: Injective `AllocId`-Renaming Bisimulation & Lockstep Transport -/

/-- Allocation metadata compatibility: identical metadata/liveness, and either identical `dims`
    (clone/normal mode) or same-rank unfolded non-broadcast `dims` (crop mode), which have
    identical `foldCoord` on every coordinate. -/
def AllocCompat (aOpt aOrig : Alloc) : Prop :=
  aOpt.elemSize = aOrig.elemSize ∧
  aOpt.storage = aOrig.storage ∧
  aOpt.alive = aOrig.alive ∧
  (aOpt.dims = aOrig.dims ∨
   (aOpt.dims.length = aOrig.dims.length ∧
    (∀ d ∈ aOpt.dims, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
    (∀ d ∈ aOrig.dims, d.stride ≠ 0 ∧ d.foldFactor ≤ 0)))

theorem allocCompat_refl (a : Alloc) : AllocCompat a a :=
  ⟨rfl, rfl, rfl, Or.inl rfl⟩

theorem allocCompat_foldCoord_eq {aOpt aOrig : Alloc} (h : AllocCompat aOpt aOrig) (c : Coord) :
    foldCoord aOpt.dims c = foldCoord aOrig.dims c := by
  rcases h.2.2.2 with hEq | ⟨hLen, hOpt, hOrig⟩
  · rw [hEq]
  · apply List.ext_getElem?
    intro d
    simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx]
    by_cases hd : d < aOpt.dims.length
    · have hd' : d < aOrig.dims.length := hLen ▸ hd
      rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hd']
      simp only [Nat.zero_add, Option.map_some, Option.some.injEq, DimVal.slotCoord]
      have h1 := hOpt aOpt.dims[d] (List.getElem_mem hd)
      have h2 := hOrig aOrig.dims[d] (List.getElem_mem hd')
      have hs1 : (aOpt.dims[d].stride == 0) = false := beq_false_of_ne h1.1
      have hs2 : (aOrig.dims[d].stride == 0) = false := beq_false_of_ne h2.1
      have hf1 : ¬ (aOpt.dims[d].foldFactor > 0) := by omega
      have hf2 : ¬ (aOrig.dims[d].foldFactor > 0) := by omega
      simp [hs1, hs2, hf1, hf2]
    · have hd' : ¬ (d < aOrig.dims.length) := by omega
      rw [List.getElem?_eq_none (Nat.le_of_not_lt hd), List.getElem?_eq_none (Nat.le_of_not_lt hd')]

/-- Backing correspondence induced by injective partial map `φ : AllocId → Option AllocId`. -/
def BackingRel (φ : AllocId → Option AllocId) : BufBacking → BufBacking → Prop
  | .none, .none => True
  | .const c₁, .const c₂ => c₁ = c₂
  | .alloc id₁, .alloc id₂ => φ id₁ = some id₂
  | _, _ => False

def BufRel (φ : AllocId → Option AllocId) (bOpt bOrig : BufferVal) : Prop :=
  bOpt.elemSize = bOrig.elemSize ∧
  bOpt.dims = bOrig.dims ∧
  bOpt.coordMap = bOrig.coordMap ∧
  BackingRel φ bOpt.backing bOrig.backing

def ValRel (φ : AllocId → Option AllocId) : RuntimeVal → RuntimeVal → Prop
  | .int x, .int y => x = y
  | .task t₁, .task t₂ => t₁ = t₂
  | .ptr p₁, .ptr p₂ =>
    match p₁, p₂ with
    | none, none => True
    | some q₁, some q₂ => q₁.coord = q₂.coord ∧ BackingRel φ q₁.backing q₂.backing
    | _, _ => False
  | .buf b₁, .buf b₂ => BufRel φ b₁ b₂
  | _, _ => False

def ValHasAllocId (id : AllocId) : RuntimeVal → Prop
  | .ptr (some p) => p.backing = .alloc id
  | .buf b => b.backing = .alloc id
  | _ => False

/-- Every coordinate inside `b.ContainsCoord` maps to a storage key covered by `mask id`. -/
def BufMaskOk (mask : AllocId → Coord → Prop) (hOpt : Heap) (b : BufferVal) : Prop :=
  ∀ id a, b.backing = .alloc id → hOpt.get? id = some a →
    ∀ c, b.ContainsCoord c → mask id (foldCoord a.dims (b.toAllocCoord c))

/-- Heap bisimulation invariant linking `hOpt` and `hOrig` under partial bijection `φ` and
    cell-agreement mask `mask`, fixing all initial allocations `< n₀` identically. -/
structure HeapRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (hOpt hOrig : Heap) : Prop where
  n0_le_opt : n₀ ≤ hOpt.allocs.length
  n0_le_orig : n₀ ≤ hOrig.allocs.length
  init_fixed : ∀ id : AllocId, id.id < n₀ →
    φ id = some id ∧ (∀ k, mask id k) ∧ hOpt.get? id = hOrig.get? id
  dom_lt : ∀ idOpt idOrig, φ idOpt = some idOrig →
    idOpt.id < hOpt.allocs.length ∧ idOrig.id < hOrig.allocs.length
  inj : ∀ id₁ id₂ idOrig, φ id₁ = some idOrig → φ id₂ = some idOrig → id₁ = id₂
  mask_fresh : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, mask id k
  alloc_rel : ∀ idOpt idOrig aOpt aOrig,
    φ idOpt = some idOrig →
    hOpt.get? idOpt = some aOpt →
    hOrig.get? idOrig = some aOrig →
    AllocCompat aOpt aOrig ∧
    (aOpt.alive = true → ∀ k, mask idOpt k → aOpt.cells k = aOrig.cells k)

/-- RuntimeState bisimulation: heaps satisfy `HeapRel`, non-heap state fields match identically. -/
def StateRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (stOpt stOrig : RuntimeState) : Prop :=
  HeapRel n₀ φ mask stOpt.heap stOrig.heap ∧
  stOpt.sems = stOrig.sems ∧
  stOpt.trace = stOrig.trace ∧
  stOpt.nextTraceToken = stOrig.nextTraceToken

/-- Environment bisimulation invariant: pointwise `ValRel`, `BufMaskOk`, `EnvCoordMapInRange`,
    and every masked allocation is referenced only through variables in `tracked`. -/
structure EnvRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (tracked : List Var) (hOpt : Heap) (envOpt envOrig : Env) : Prop where
  val_rel : ∀ v, match envOpt v, envOrig v with
    | none, none => True
    | some r₁, some r₂ => ValRel φ r₁ r₂
    | _, _ => False
  mask_ok : ∀ v b, envOpt v = some (.buf b) → BufMaskOk mask hOpt b
  tracked_ok : ∀ v rv, envOpt v = some rv → v ∉ tracked →
    ∀ id, ValHasAllocId id rv → ∀ k, mask id k
  range_ok : EnvCoordMapInRange envOpt
  init_live : ∀ v rv id a, envOpt v = some rv → ValHasAllocId id rv →
    id.id < n₀ → hOpt.get? id = some a → a.alive = true

theorem heapRel_init (h : Heap) :
    HeapRel h.allocs.length (fun id => if id.id < h.allocs.length then some id else none)
      (fun _ _ => True) h h where
  n0_le_opt := Nat.le_refl _
  n0_le_orig := Nat.le_refl _
  init_fixed := fun id hid => ⟨by simp [hid], fun _ => trivial, rfl⟩
  dom_lt := fun idOpt idOrig hφ => by
    split at hφ
    · simp only [Option.some.injEq] at hφ; subst hφ; exact ⟨‹_›, ‹_›⟩
    · cases hφ
  inj := fun id₁ id₂ idOrig h1 h2 => by
    split at h1 <;> [simp only [Option.some.injEq] at h1; cases h1]
    split at h2 <;> [simp only [Option.some.injEq] at h2; cases h2]
    rw [h1, h2]
  mask_fresh := fun _ _ _ => trivial
  alloc_rel := fun idOpt idOrig aOpt aOrig hφ h1 h2 => by
    split at hφ <;> [simp only [Option.some.injEq] at hφ; cases hφ]
    subst hφ; rw [h1, Option.some.injEq] at h2; subst h2
    exact ⟨allocCompat_refl aOpt, fun _ _ _ => rfl⟩

theorem heapRel_init_id_ge {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    {idOpt idOrig : AllocId} (hφ : φ idOpt = some idOrig) (hGe : n₀ ≤ idOpt.id) :
    n₀ ≤ idOrig.id := by
  by_contra hLt
  have hLt' : idOrig.id < n₀ := Nat.lt_of_not_ge hLt
  have hFix := (hH.init_fixed idOrig hLt').1
  have hEq := hH.inj idOpt idOrig idOrig hφ hFix
  rw [hEq] at hGe; omega

theorem bufRel_isNull {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) : bOpt.isNull = bOrig.isNull := by
  unfold BufferVal.isNull
  have hB := h.2.2.2
  cases hb1 : bOpt.backing <;> cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel, BufBacking.isNone] at hB ⊢

theorem bufRel_isEmpty {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) : bOpt.isEmpty = bOrig.isEmpty := by
  simp [BufferVal.isEmpty, h.2.1]

theorem bufRel_rank {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) : bOpt.rank = bOrig.rank := by
  simp [BufferVal.rank, h.2.1]

theorem bufRel_containsCoord {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) (c : Coord) : bOpt.containsCoord c = bOrig.containsCoord c := by
  simp [BufferVal.containsCoord, h.2.1]

theorem bufRel_ContainsCoord_iff {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) (c : Coord) : bOpt.ContainsCoord c ↔ bOrig.ContainsCoord c := by
  simp [BufferVal.ContainsCoord, h.2.1]

theorem bufRel_toAllocCoord {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (h : BufRel φ bOpt bOrig) (c : Coord) : bOpt.toAllocCoord c = bOrig.toAllocCoord c := by
  simp [BufferVal.toAllocCoord, h.2.2.1]

theorem bufRel_readBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig)
    (hM : BufMaskOk mask hOpt bOpt) (c : Coord) :
    hOpt.readBuf bOpt c = hOrig.readBuf bOrig c := by
  unfold Heap.readBuf
  rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c]
  cases hCont : bOrig.containsCoord c with
  | false => rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hBack := hB.2.2.2
    cases hb1 : bOpt.backing with
    | none => cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
    | const cb1 =>
      cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
      subst hBack; rfl
    | alloc id1 =>
      cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
      rename_i id2
      obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hBack
      have hG1 : ∃ a1, hOpt.get? id1 = some a1 := by
        unfold Heap.get?; exact ⟨hOpt.allocs[id1.id], List.getElem?_eq_getElem hLt1⟩
      have hG2 : ∃ a2, hOrig.get? id2 = some a2 := by
        unfold Heap.get?; exact ⟨hOrig.allocs[id2.id], List.getElem?_eq_getElem hLt2⟩
      rcases hG1 with ⟨a1, ha1⟩; rcases hG2 with ⟨a2, ha2⟩
      obtain ⟨hComp, hCells⟩ := hH.alloc_rel id1 id2 a1 a2 hBack ha1 ha2
      simp only [ha1, ha2, hComp.2.2.1]
      cases hAl : a2.alive with
      | false => rfl
      | true =>
        simp only [↓reduceIte, Alloc.read, allocCompat_foldCoord_eq hComp]
        have hContOpt : bOpt.ContainsCoord c := by
          rw [bufRel_ContainsCoord_iff hB c]
          unfold BufferVal.containsCoord at hCont
          unfold BufferVal.ContainsCoord
          rw [List.all_eq_true] at hCont
          intro i d hd
          have hi : i < bOrig.dims.length := (List.getElem?_eq_some_iff.mp hd).1
          have hmem : (d, i) ∈ bOrig.dims.zipIdx := by
            rw [List.mem_iff_getElem]; refine ⟨i, by simp [hi], ?_⟩
            rw [List.getElem_zipIdx]
            have hEq : bOrig.dims[i] = d := Option.some.inj (by rw [← List.getElem?_eq_getElem hi, hd])
            simp [hEq]
          exact (DimVal.contains_iff d _).mp (hCont (d, i) hmem)
        have hMask := hM id1 a1 hb1 ha1 c hContOpt
        rw [bufRel_toAllocCoord hB c, allocCompat_foldCoord_eq hComp] at hMask
        exact hCells (hComp.2.2.1.trans hAl) _ hMask

theorem bufRel_readMathBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig)
    (hM : BufMaskOk mask hOpt bOpt) :
    readMathBuf hOpt bOpt = readMathBuf hOrig bOrig := by
  unfold readMathBuf
  simp only [bufRel_rank hB, hB.1, hB.2.1]
  congr 1; funext c
  exact bufRel_readBuf hH hB hM c

theorem bufRel_writeBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig)
    (c : Coord) (v : Val) :
    match hOpt.writeBuf bOpt c v, hOrig.writeBuf bOrig c v with
    | some hOpt', some hOrig' =>
      HeapRel n₀ φ mask hOpt' hOrig' ∧
      hOpt'.allocs.length = hOpt.allocs.length ∧
      hOrig'.allocs.length = hOrig.allocs.length ∧
      (∀ id aOpt, hOpt.get? id = some aOpt → ∃ aOpt', hOpt'.get? id = some aOpt' ∧ aOpt'.dims = aOpt.dims)
    | none, none => True
    | _, _ => False := by
  unfold Heap.writeBuf
  rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c]
  cases hCont : bOrig.containsCoord c with
  | false => trivial
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hBack := hB.2.2.2
    cases hb1 : bOpt.backing with
    | none => cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
    | const _ => cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
    | alloc id1 =>
      cases hb2 : bOrig.backing <;> simp [hb1, hb2, BackingRel] at hBack ⊢
      rename_i id2
      obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hBack
      have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := by
        unfold Heap.get?; exact List.getElem?_eq_getElem hLt1
      have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := by
        unfold Heap.get?; exact List.getElem?_eq_getElem hLt2
      set a1 := hOpt.allocs[id1.id]
      set a2 := hOrig.allocs[id2.id]
      obtain ⟨hComp, hCells⟩ := hH.alloc_rel id1 id2 a1 a2 hBack hG1 hG2
      simp only [hG1, hG2, hComp.2.2.1]
      cases hAl : a2.alive with
      | false => trivial
      | true =>
        simp only [↓reduceIte]
        have hFoldEq := allocCompat_foldCoord_eq hComp (bOrig.toAllocCoord c)
        refine ⟨?_, by simp, by simp, fun id a hId => ?_⟩
        · refine
            { n0_le_opt := by simpa using hH.n0_le_opt
              n0_le_orig := by simpa using hH.n0_le_orig
              init_fixed := fun id hid => by
                obtain ⟨hφId, hMaskId, hGetId⟩ := hH.init_fixed id hid
                refine ⟨hφId, hMaskId, ?_⟩
                unfold Heap.get? at hGetId ⊢
                by_cases hEq1 : id = id1
                · subst hEq1
                  have hEq2 : id = id2 := Option.some.inj (hφId.symm.trans hBack)
                  subst hEq2
                  have haEq : a1 = a2 := Option.some.inj (hG1.symm.trans (hGetId.trans hG2))
                  simp [List.getElem?_set_self hLt1, List.getElem?_set_self hLt2, haEq]
                · have hNe2 : id ≠ id2 := fun h => hEq1 (hH.inj id id1 id2 (h ▸ hφId) hBack)
                  have hn1 : id1.id ≠ id.id := fun h => hEq1 (by cases id; cases id1; simp_all)
                  have hn2 : id2.id ≠ id.id := fun h => hNe2 (by cases id; cases id2; simp_all)
                  rw [List.getElem?_set_ne hn1, List.getElem?_set_ne hn2]; exact hGetId
              dom_lt := fun i1 i2 hφ => by simpa using hH.dom_lt i1 i2 hφ
              inj := hH.inj
              mask_fresh := fun id hid k => hH.mask_fresh id (by simpa using hid) k
              alloc_rel := fun i1 i2 b1 b2 hφ hg1 hg2 => by
                unfold Heap.get? at hg1 hg2
                by_cases hEq1 : i1 = id1
                · subst hEq1
                  have hEq2 : i2 = id2 := Option.some.inj (hφ.symm.trans hBack)
                  subst hEq2
                  rw [List.getElem?_set_self hLt1, Option.some.injEq] at hg1; subst b1
                  rw [List.getElem?_set_self hLt2, Option.some.injEq] at hg2; subst b2
                  refine ⟨hComp, fun _ k hk => ?_⟩
                  simp only [Alloc.write, hFoldEq]
                  split
                  · rfl
                  · exact hCells (hComp.2.2.1.trans hAl) k hk
                · have hNe2 : i2 ≠ id2 := fun h => hEq1 (hH.inj i1 id1 id2 (h ▸ hφ) hBack)
                  have hn1 : id1.id ≠ i1.id := fun h => hEq1 (by cases i1; cases id1; simp_all)
                  have hn2 : id2.id ≠ i2.id := fun h => hNe2 (by cases i2; cases id2; simp_all)
                  rw [List.getElem?_set_ne hn1] at hg1
                  rw [List.getElem?_set_ne hn2] at hg2
                  exact hH.alloc_rel i1 i2 b1 b2 hφ hg1 hg2 }
        · unfold Heap.get? at hId ⊢
          by_cases hEq : id1.id = id.id
          · rw [← hEq, List.getElem?_set_self hLt1]
            have hA : a = a1 := Option.some.inj (by rw [← hId, ← hEq]; exact List.getElem?_eq_getElem hLt1)
            exact ⟨_, rfl, by simp [Alloc.write, hA]⟩
          · rw [List.getElem?_set_ne hEq]; exact ⟨a, hId, rfl⟩

theorem envRel_lookupBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) (v : Var) :
    match envOpt.lookupBuf v, envOrig.lookupBuf v with
    | some bOpt, some bOrig =>
      BufRel φ bOpt bOrig ∧ BufMaskOk mask hOpt bOpt ∧ BufCoordMapInRange bOpt ∧
      (∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    | none, none => True
    | _, _ => False := by
  have hv := hE.val_rel v
  unfold Env.lookupBuf
  cases h1 : envOpt v with
  | none => cases h2 : envOrig v <;> simp [h1, h2] at hv ⊢
  | some r1 =>
    cases h2 : envOrig v with
    | none => simp [h1, h2] at hv
    | some r2 =>
      simp only [h1, h2] at hv
      cases r1 with
      | buf b1 =>
        cases r2 with
        | buf b2 =>
          exact ⟨hv, hE.mask_ok v b1 h1, hE.range_ok v b1 h1,
            fun id a hBk hLt hG => hE.init_live v (.buf b1) id a h1 hBk hLt hG⟩
        | _ => cases hv
      | int _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
      | task _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
      | ptr _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢

theorem lookupBuffers_cons (env : Env) (v : Var) (rest : List Var) :
    lookupBuffers env (v :: rest) =
      match env.lookupBuf v with
      | none => .error (.unboundVar v)
      | some b =>
        match lookupBuffers env rest with
        | .error e => .error e
        | .ok bs => .ok (b :: bs) := by
  unfold lookupBuffers
  rw [List.mapM_cons]
  simp only [bind, Except.bind, pure, Except.pure]
  cases env.lookupBuf v with
  | none => rfl
  | some _ => dsimp only; split <;> simp_all

theorem envRel_lookupBuffers {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    ∀ syms : List Var,
      match lookupBuffers envOpt syms, lookupBuffers envOrig syms with
      | .ok bsOpt, .ok bsOrig =>
        bsOpt.length = bsOrig.length ∧
        ∀ (i : Nat) b1 b2, bsOpt[i]? = some b1 → bsOrig[i]? = some b2 →
          BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
          (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | [] => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure]
    exact ⟨trivial, fun _ _ _ h1 _ => by simp at h1⟩
  | v :: rest => by
    have hv := envRel_lookupBuf hE v
    have hr := envRel_lookupBuffers hE rest
    rw [lookupBuffers_cons, lookupBuffers_cons]
    cases h1 : envOpt.lookupBuf v with
    | none =>
      cases h2 : envOrig.lookupBuf v with
      | none => rfl
      | some _ => simp [h1, h2] at hv
    | some b1 =>
      cases h2 : envOrig.lookupBuf v with
      | none => simp [h1, h2] at hv
      | some b2 =>
        simp only [h1, h2] at hv
        cases hR1 : lookupBuffers envOpt rest with
        | error e1 =>
          cases hR2 : lookupBuffers envOrig rest with
          | error e2 => simp only [hR1, hR2] at hr; exact hr
          | ok _ => simp [hR1, hR2] at hr
        | ok bs1 =>
          cases hR2 : lookupBuffers envOrig rest with
          | error _ => simp [hR1, hR2] at hr
          | ok bs2 =>
            simp only [hR1, hR2] at hr
            refine ⟨congrArg (· + 1) hr.1, fun i x1 x2 hx1 hx2 => ?_⟩
            cases i with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at hx1 hx2
              subst hx1; subst hx2; exact hv
            | succ i' =>
              simp only [List.getElem?_cons_succ] at hx1 hx2
              exact hr.2 i' x1 x2 hx1 hx2

theorem valRel_isTruthy {φ : AllocId → Option AllocId} {r1 r2 : RuntimeVal}
    (h : ValRel φ r1 r2) : r1.isTruthy = r2.isTruthy := by
  cases r1 with
  | int _ => cases r2 with | int _ => simp only [ValRel] at h; subst h; rfl | _ => cases h
  | buf _ => cases r2 with | buf _ => rfl | _ => cases h
  | ptr p1 =>
    cases r2 with
    | ptr p2 => cases p1 <;> cases p2 <;> simp [RuntimeVal.isTruthy, ValRel] at h ⊢
    | _ => cases h
  | task _ => cases r2 with | task _ => rfl | _ => cases h

theorem evalBinOp_and (a b : RuntimeVal) :
    evalBinOp .and a b = .ok (.int (ofBool (a.isTruthy && b.isTruthy))) := by
  cases a with
  | int n =>
    cases b with
    | int m => rfl
    | buf _ => by_cases hn : n = 0 <;> simp [evalBinOp, hn]
    | ptr _ => by_cases hn : n = 0 <;> simp [evalBinOp, hn]
    | task _ => rfl
  | buf _ => cases b <;> rfl
  | ptr _ => cases b <;> rfl
  | task _ => cases b <;> rfl

theorem evalBinOp_or (a b : RuntimeVal) :
    evalBinOp .or a b = .ok (.int (ofBool (a.isTruthy || b.isTruthy))) := by
  cases a with
  | int n =>
    cases b with
    | int m => rfl
    | buf _ => by_cases hn : n = 0 <;> simp [evalBinOp, hn]
    | ptr _ => by_cases hn : n = 0 <;> simp [evalBinOp, hn]
    | task _ => rfl
  | buf _ => cases b <;> rfl
  | ptr _ => cases b <;> rfl
  | task _ => cases b <;> rfl

theorem evalBinOp_rel {φ : AllocId → Option AllocId} (op : BinOp) {a1 a2 b1 b2 : RuntimeVal}
    (ha : ValRel φ a1 a2) (hb : ValRel φ b1 b2) :
    match evalBinOp op a1 b1, evalBinOp op a2 b2 with
    | .ok r1, .ok r2 => ValRel φ r1 r2
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  cases op with
  | and =>
    rw [evalBinOp_and, evalBinOp_and, valRel_isTruthy ha, valRel_isTruthy hb]; exact rfl
  | or =>
    rw [evalBinOp_or, evalBinOp_or, valRel_isTruthy ha, valRel_isTruthy hb]; exact rfl
  | add | sub | mul | div | mod | min | max | eq | ne | lt | le =>
    cases a1 with
    | int x =>
      cases a2 with
      | int x2 =>
        simp only [ValRel] at ha; subst ha
        cases b1 with
        | int y => cases b2 with | int y2 => simp only [ValRel] at hb; subst hb; simp [evalBinOp, ValRel] | _ => cases hb
        | buf _ => cases b2 with | buf _ => by_cases hx : x = 0 <;> simp [evalBinOp, hx, ValRel] | _ => cases hb
        | ptr p1 =>
          cases b2 with
          | ptr p2 =>
            cases p1 with
            | none => cases p2 with
              | none => by_cases hx : x = 0 <;> simp [evalBinOp, hx, ValRel]
              | some _ => cases hb
            | some _ => cases p2 with
              | none => cases hb
              | some _ => by_cases hx : x = 0 <;> simp [evalBinOp, hx, ValRel]
          | _ => cases hb
        | task _ => cases b2 with | task _ => simp [evalBinOp] | _ => cases hb
      | _ => cases ha
    | buf _ =>
      cases a2 with
      | buf _ =>
        cases b1 with
        | int y => cases b2 with | int y2 => simp only [ValRel] at hb; subst hb; by_cases hy : y = 0 <;> simp [evalBinOp, hy, ValRel] | _ => cases hb
        | buf _ => cases b2 with | buf _ => simp [evalBinOp] | _ => cases hb
        | ptr _ => cases b2 with | ptr _ => simp [evalBinOp] | _ => cases hb
        | task _ => cases b2 with | task _ => simp [evalBinOp] | _ => cases hb
      | _ => cases ha
    | ptr p1 =>
      cases a2 with
      | ptr p2 =>
        cases b1 with
        | int y =>
          cases b2 with
          | int y2 =>
            simp only [ValRel] at hb; subst hb
            cases p1 with
            | none => cases p2 with
              | none => by_cases hy : y = 0 <;> simp [evalBinOp, hy, ValRel]
              | some _ => cases ha
            | some _ => cases p2 with
              | none => cases ha
              | some _ => by_cases hy : y = 0 <;> simp [evalBinOp, hy, ValRel]
          | _ => cases hb
        | buf _ => cases b2 with | buf _ => simp [evalBinOp] | _ => cases hb
        | ptr _ => cases b2 with | ptr _ => simp [evalBinOp] | _ => cases hb
        | task _ => cases b2 with | task _ => simp [evalBinOp] | _ => cases hb
      | _ => cases ha
    | task _ =>
      cases a2 with
      | task _ =>
        cases b1 with
        | int _ => cases b2 with | int _ => simp [evalBinOp] | _ => cases hb
        | buf _ => cases b2 with | buf _ => simp [evalBinOp] | _ => cases hb
        | ptr _ => cases b2 with | ptr _ => simp [evalBinOp] | _ => cases hb
        | task _ => cases b2 with | task _ => simp [evalBinOp] | _ => cases hb
      | _ => cases ha

theorem bufRel_bufferAt {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (coords : List (Option Int)) :
    ValRel φ (.ptr (bOpt.bufferAt coords)) (.ptr (bOrig.bufferAt coords)) := by
  have hNull : bOpt.backing.isNone = bOrig.backing.isNone := bufRel_isNull hB
  rcases bOpt with ⟨bk1, es1, ds1, cm1⟩
  rcases bOrig with ⟨bk2, es2, ds2, cm2⟩
  rcases hB with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.bufferAt BufferVal.dim BufferVal.rank BufferVal.toAllocCoord
  dsimp only
  dsimp only at hNull
  rw [hNull]
  split
  · simp [ValRel]
  · split
    · simp [ValRel]
    · simp [ValRel, hBk]

/- Lockstep transport for pure `evalExpr` under `EnvRel` (no state mutation). -/
mutual

theorem evalExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (e : Expr) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState),
      isPureExpr e = true →
      (∀ v, match envOpt v, envOrig v with
        | none, none => True
        | some r₁, some r₂ => ValRel φ r₁ r₂
        | _, _ => False) →
      match evalExpr fnEnv taskDone envOpt stOpt e, evalExpr fnEnv taskDone envOrig stOrig e with
      | .ok (r1, s1), .ok (r2, s2) => ValRel φ r1 r2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | .var sym, envOpt, envOrig, stOpt, stOrig, _, hV => by
    have hv := hV sym
    simp only [evalExpr]
    cases h1 : envOpt sym <;> cases h2 : envOrig sym <;> simp [h1, h2] at hv ⊢
    exact hv
  | .bufField sym field, envOpt, envOrig, stOpt, stOrig, _, hV => by
    have hv := hV sym
    simp only [evalExpr, Env.lookupBuf]
    cases h1 : envOpt sym with
    | none => cases h2 : envOrig sym <;> simp [h1, h2] at hv ⊢
    | some r1 =>
      cases h2 : envOrig sym with
      | none => simp [h1, h2] at hv
      | some r2 =>
        simp only [h1, h2] at hv
        cases r1 with
        | buf b1 =>
          cases r2 with
          | buf b2 =>
            simp only [Option.bind_some, RuntimeVal.asBuf?, evalBufField, bufRel_rank hv,
              hv.1, BufferVal.dim, hv.2.1]
            cases field <;> simp [ValRel]
          | _ => cases hv
        | int _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
        | ptr _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
        | task _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
  | .const _, _, _, _, _, _, _ => by simp [evalExpr, ValRel]
  | .constBuf _, _, _, _, _, _, _ => by simp [evalExpr, ValRel, BufRel, BackingRel, BufferVal.ofConst]
  | .letE lets body, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    have hL := evalLetExprBindings_rel fnEnv taskDone lets envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalExpr]
    cases h1 : evalLetExprBindings fnEnv taskDone envOpt stOpt lets with
    | error e1 =>
      cases h2 : evalLetExprBindings fnEnv taskDone envOrig stOrig lets with
      | error e2 => simp only [h1, h2] at hL; simp [bind, Except.bind, hL]
      | ok _ => simp [h1, h2] at hL
    | ok p1 =>
      cases h2 : evalLetExprBindings fnEnv taskDone envOrig stOrig lets with
      | error _ => simp [h1, h2] at hL
      | ok p2 =>
        simp only [h1, h2] at hL
        rcases hL with ⟨hV', hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2]
        exact evalExpr_rel fnEnv taskDone body p1.1 p2.1 stOpt stOrig hP.2 hV'
  | .binOp op a b, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    have hA := evalExpr_rel fnEnv taskDone a envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalExpr]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt a with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig a with
      | error e2 => simp only [h1, h2] at hA; simp [bind, Except.bind, hA]
      | ok _ => simp [h1, h2] at hA
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig a with
      | error _ => simp [h1, h2] at hA
      | ok p2 =>
        simp only [h1, h2] at hA
        rcases hA with ⟨hVA, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2]
        have hB := evalExpr_rel fnEnv taskDone b envOpt envOrig stOpt stOrig hP.2 hV
        cases h3 : evalExpr fnEnv taskDone envOpt stOpt b with
        | error e1 =>
          cases h4 : evalExpr fnEnv taskDone envOrig stOrig b with
          | error e2 => simp only [h3, h4] at hB; exact hB
          | ok _ => simp [h3, h4] at hB
        | ok q1 =>
          cases h4 : evalExpr fnEnv taskDone envOrig stOrig b with
          | error _ => simp [h3, h4] at hB
          | ok q2 =>
            simp only [h3, h4] at hB
            rcases hB with ⟨hVB, hT1, hT2⟩
            have hOp := evalBinOp_rel op hVA hVB
            cases ho1 : evalBinOp op p1.1 q1.1 with
            | error e1 =>
              cases ho2 : evalBinOp op p2.1 q2.1 <;> simp [ho1, ho2] at hOp ⊢; exact hOp
            | ok r1 =>
              cases ho2 : evalBinOp op p2.1 q2.1 with
              | error _ => simp [ho1, ho2] at hOp
              | ok r2 => simp only [ho1, ho2] at hOp; simp [ho1, ho2, hT1, hT2]; exact hOp
  | .not a, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    have hA := evalExpr_rel fnEnv taskDone a envOpt envOrig stOpt stOrig hP hV
    simp only [evalExpr]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt a with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig a with
      | error e2 => simp only [h1, h2] at hA; simp [bind, Except.bind, hA]
      | ok _ => simp [h1, h2] at hA
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig a with
      | error _ => simp [h1, h2] at hA
      | ok p2 =>
        simp only [h1, h2] at hA
        rcases hA with ⟨hVA, hS1, hS2⟩
        simp [bind, Except.bind, valRel_isTruthy hVA, ValRel, hS1, hS2]
  | .select c t f, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    have hC := evalExpr_rel fnEnv taskDone c envOpt envOrig stOpt stOrig hP.1.1 hV
    simp only [evalExpr]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt c with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig c with
      | error e2 => simp only [h1, h2] at hC; simp [bind, Except.bind, hC]
      | ok _ => simp [h1, h2] at hC
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig c with
      | error _ => simp [h1, h2] at hC
      | ok p2 =>
        simp only [h1, h2] at hC
        rcases hC with ⟨hVC, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2, valRel_isTruthy hVC]
        by_cases hTr : p2.1.isTruthy = true
        · simp only [hTr, ↓reduceIte]
          exact evalExpr_rel fnEnv taskDone t envOpt envOrig stOpt stOrig hP.1.2 hV
        · simp only [hTr]
          exact evalExpr_rel fnEnv taskDone f envOpt envOrig stOpt stOrig hP.2 hV
  | .call fnId args, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    have hA := evalIntExprList_rel fnEnv taskDone args envOpt envOrig stOpt stOrig hP hV
    simp only [evalExpr]
    cases h1 : evalIntExprList fnEnv taskDone envOpt stOpt args with
    | error e1 =>
      cases h2 : evalIntExprList fnEnv taskDone envOrig stOrig args with
      | error e2 => simp only [h1, h2] at hA; simp [bind, Except.bind, hA]
      | ok _ => simp [h1, h2] at hA
    | ok p1 =>
      cases h2 : evalIntExprList fnEnv taskDone envOrig stOrig args with
      | error _ => simp [h1, h2] at hA
      | ok p2 =>
        simp only [h1, h2] at hA
        rcases hA with ⟨hEq, hS1, hS2⟩
        simp only [bind, Except.bind, hEq, hS1, hS2]
        cases fnEnv fnId p2.1 <;> simp [ValRel]
  | .intrinsic fn args, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    cases fn with
    | abs =>
      cases args with | nil => simp [evalExpr] | cons o r =>
      cases o with | none => simp [evalExpr] | some e =>
      cases r with | cons _ _ => simp [evalExpr] | nil =>
      simp only [isPureExprOptList, Bool.and_true] at hP
      have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP.2 hV
      simp only [evalExpr]
      cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
      | error e1 =>
        cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
        | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
        | ok _ => simp [h1, h2] at hE
      | ok p1 =>
        cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
        | error _ => simp [h1, h2] at hE
        | ok p2 =>
          simp only [h1, h2] at hE; rcases hE with ⟨hVE, hS1, hS2⟩
          simp only [bind, Except.bind, hS1, hS2]
          rcases p1 with ⟨v1, _⟩; rcases p2 with ⟨v2, _⟩
          cases v1 <;> cases v2 <;> simp [ValRel] at hVE ⊢
          subst hVE; rfl
    | andThen =>
      simp only [evalExpr]
      exact evalShortCircuit_rel fnEnv taskDone args true envOpt envOrig stOpt stOrig hP.2 hV
    | orElse =>
      simp only [evalExpr]
      exact evalShortCircuit_rel fnEnv taskDone args false envOpt envOrig stOpt stOrig hP.2 hV
    | bufferAt =>
      cases args with | nil => simp [evalExpr] | cons o r =>
      cases o with | none => simp [evalExpr] | some e0 =>
      cases e0 with
      | var sym =>
        simp only [isPureExprOptList, isPureExpr, Bool.true_and] at hP
        have hv := hV sym
        simp only [evalExpr, Env.lookupBuf]
        cases h1 : envOpt sym with
        | none => cases h2 : envOrig sym <;> simp [h1, h2] at hv ⊢
        | some r1 =>
          cases h2 : envOrig sym with
          | none => simp [h1, h2] at hv
          | some r2 =>
            simp only [h1, h2] at hv
            cases r1 with
            | buf b1 =>
              cases r2 with
              | buf b2 =>
                simp only [Option.bind_some, RuntimeVal.asBuf?]
                have hR := evalOptIntExprList_rel fnEnv taskDone r envOpt envOrig stOpt stOrig hP.2 hV
                cases ho1 : evalOptIntExprList fnEnv taskDone envOpt stOpt r with
                | error e1 =>
                  cases ho2 : evalOptIntExprList fnEnv taskDone envOrig stOrig r with
                  | error e2 => simp only [ho1, ho2] at hR; simp [bind, Except.bind, hR]
                  | ok _ => simp [ho1, ho2] at hR
                | ok q1 =>
                  cases ho2 : evalOptIntExprList fnEnv taskDone envOrig stOrig r with
                  | error _ => simp [ho1, ho2] at hR
                  | ok q2 =>
                    simp only [ho1, ho2] at hR; rcases hR with ⟨hEq, hS1, hS2⟩
                    simp only [bind, Except.bind, hEq, hS1, hS2]
                    exact ⟨bufRel_bufferAt hv q2.1, trivial, trivial⟩
              | _ => cases hv
            | int _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | ptr _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | task _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
      | _ => simp [evalExpr]
    | bufferSizeBytes =>
      cases args with | nil => simp [evalExpr] | cons o r =>
      cases o with | none => simp [evalExpr] | some e0 =>
      cases e0 with
      | var sym =>
        cases r with | cons _ _ => simp [evalExpr] | nil =>
        have hv := hV sym
        simp only [evalExpr, Env.lookupBuf]
        cases h1 : envOpt sym with
        | none => cases h2 : envOrig sym <;> simp [h1, h2, ValRel] at hv ⊢
        | some r1 =>
          cases h2 : envOrig sym with
          | none => simp [h1, h2] at hv
          | some r2 =>
            simp only [h1, h2] at hv
            cases r1 with
            | buf b1 =>
              cases r2 with
              | buf b2 => simp [RuntimeVal.asBuf?, BufferVal.sizeBytes, hv.1, hv.2.1, ValRel]
              | _ => cases hv
            | int _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | ptr _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | task _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
      | _ => simp [evalExpr]
    | validateBuffer =>
      cases args with | nil => simp [evalExpr] | cons o r =>
      cases o with | none => simp [evalExpr] | some e0 =>
      cases e0 with
      | var sym =>
        cases r with | cons _ _ => simp [evalExpr] | nil =>
        have hv := hV sym
        simp only [evalExpr, Env.lookupBuf]
        cases h1 : envOpt sym with
        | none => cases h2 : envOrig sym <;> simp [h1, h2, ValRel] at hv ⊢
        | some r1 =>
          cases h2 : envOrig sym with
          | none => simp [h1, h2] at hv
          | some r2 =>
            simp only [h1, h2] at hv
            cases r1 with
            | buf b1 =>
              cases r2 with
              | buf b2 => simp [RuntimeVal.asBuf?, BufferVal.validate, hv.1, hv.2.1, ValRel]
              | _ => cases hv
            | int _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | ptr _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
            | task _ => cases r2 <;> simp [ValRel, RuntimeVal.asBuf?] at hv ⊢
      | _ => simp [evalExpr]
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [isPureIntrinsic] at hP

theorem evalLetExprBindings_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState),
      isPureExprLets lets = true →
      (∀ v, match envOpt v, envOrig v with
        | none, none => True
        | some r₁, some r₂ => ValRel φ r₁ r₂
        | _, _ => False) →
      match evalLetExprBindings fnEnv taskDone envOpt stOpt lets,
            evalLetExprBindings fnEnv taskDone envOrig stOrig lets with
      | .ok (e1', s1'), .ok (e2', s2') =>
        (∀ v, match e1' v, e2' v with
          | none, none => True
          | some r₁, some r₂ => ValRel φ r₁ r₂
          | _, _ => False) ∧ s1' = stOpt ∧ s2' = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | [], _, _, _, _, _, hV => by simp only [evalLetExprBindings]; exact ⟨hV, trivial, trivial⟩
  | (w, e) :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP
    have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalLetExprBindings]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
      | ok _ => simp [h1, h2] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error _ => simp [h1, h2] at hE
      | ok p2 =>
        simp only [h1, h2] at hE
        rcases hE with ⟨hVE, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2]
        apply evalLetExprBindings_rel fnEnv taskDone rest _ _ stOpt stOrig hP.2
        intro v
        by_cases hvw : v = w
        · subst hvw; simp [Env.set_same, hVE]
        · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hV v

theorem evalIntExprList_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) :
    ∀ (es : List Expr) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState),
      isPureExprList es = true →
      (∀ v, match envOpt v, envOrig v with
        | none, none => True
        | some r₁, some r₂ => ValRel φ r₁ r₂
        | _, _ => False) →
      match evalIntExprList fnEnv taskDone envOpt stOpt es,
            evalIntExprList fnEnv taskDone envOrig stOrig es with
      | .ok (xs1, s1), .ok (xs2, s2) => xs1 = xs2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | [], _, _, _, _, _, _ => by simp only [evalIntExprList]; exact ⟨trivial, trivial, trivial⟩
  | e :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprList, Bool.and_eq_true] at hP
    have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalIntExprList]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
      | ok _ => simp [h1, h2] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error _ => simp [h1, h2] at hE
      | ok p2 =>
        simp only [h1, h2] at hE
        rcases hE with ⟨hVE, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2]
        rcases p1 with ⟨v1, _⟩; rcases p2 with ⟨v2, _⟩
        cases v1 <;> cases v2 <;> simp [ValRel] at hVE ⊢
        subst hVE
        have hR := evalIntExprList_rel fnEnv taskDone rest envOpt envOrig stOpt stOrig hP.2 hV
        cases hr1 : evalIntExprList fnEnv taskDone envOpt stOpt rest with
        | error e1 =>
          cases hr2 : evalIntExprList fnEnv taskDone envOrig stOrig rest with
          | error e2 => simp only [hr1, hr2] at hR; exact hR
          | ok _ => simp [hr1, hr2] at hR
        | ok q1 =>
          cases hr2 : evalIntExprList fnEnv taskDone envOrig stOrig rest with
          | error _ => simp [hr1, hr2] at hR
          | ok q2 =>
            simp only [hr1, hr2] at hR; rcases hR with ⟨hEq, hT1, hT2⟩
            exact ⟨by rw [hEq], hT1, hT2⟩

theorem evalOptIntExprList_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState),
      isPureExprOptList es = true →
      (∀ v, match envOpt v, envOrig v with
        | none, none => True
        | some r₁, some r₂ => ValRel φ r₁ r₂
        | _, _ => False) →
      match evalOptIntExprList fnEnv taskDone envOpt stOpt es,
            evalOptIntExprList fnEnv taskDone envOrig stOrig es with
      | .ok (xs1, s1), .ok (xs2, s2) => xs1 = xs2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | [], _, _, _, _, _, _ => by simp only [evalOptIntExprList]; exact ⟨trivial, trivial, trivial⟩
  | none :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    have hR := evalOptIntExprList_rel fnEnv taskDone rest envOpt envOrig stOpt stOrig hP hV
    simp only [evalOptIntExprList, bind, Except.bind]
    cases hr1 : evalOptIntExprList fnEnv taskDone envOpt stOpt rest with
    | error e1 =>
      cases hr2 : evalOptIntExprList fnEnv taskDone envOrig stOrig rest with
      | error e2 => simp only [hr1, hr2] at hR; exact hR
      | ok _ => simp [hr1, hr2] at hR
    | ok q1 =>
      cases hr2 : evalOptIntExprList fnEnv taskDone envOrig stOrig rest with
      | error _ => simp [hr1, hr2] at hR
      | ok q2 =>
        simp only [hr1, hr2] at hR; rcases hR with ⟨hEq, hT1, hT2⟩
        exact ⟨by rw [hEq], hT1, hT2⟩
  | some e :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalOptIntExprList]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
      | ok _ => simp [h1, h2] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error _ => simp [h1, h2] at hE
      | ok p2 =>
        simp only [h1, h2] at hE; rcases hE with ⟨hVE, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2]
        rcases p1 with ⟨v1, _⟩; rcases p2 with ⟨v2, _⟩
        cases v1 <;> cases v2 <;> simp [ValRel] at hVE ⊢
        subst hVE
        have hR := evalOptIntExprList_rel fnEnv taskDone rest envOpt envOrig stOpt stOrig hP.2 hV
        cases hr1 : evalOptIntExprList fnEnv taskDone envOpt stOpt rest with
        | error e1 =>
          cases hr2 : evalOptIntExprList fnEnv taskDone envOrig stOrig rest with
          | error e2 => simp only [hr1, hr2] at hR; exact hR
          | ok _ => simp [hr1, hr2] at hR
        | ok q1 =>
          cases hr2 : evalOptIntExprList fnEnv taskDone envOrig stOrig rest with
          | error _ => simp [hr1, hr2] at hR
          | ok q2 =>
            simp only [hr1, hr2] at hR; rcases hR with ⟨hEq, hT1, hT2⟩
            exact ⟨by rw [hEq], hT1, hT2⟩

theorem evalShortCircuit_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (isAnd : Bool) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState),
      isPureExprOptList es = true →
      (∀ v, match envOpt v, envOrig v with
        | none, none => True
        | some r₁, some r₂ => ValRel φ r₁ r₂
        | _, _ => False) →
      match evalShortCircuit fnEnv taskDone envOpt stOpt isAnd es,
            evalShortCircuit fnEnv taskDone envOrig stOrig isAnd es with
      | .ok (r1, s1), .ok (r2, s2) => ValRel φ r1 r2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False
  | [], _, _, _, _, _, _, _ => by simp [evalShortCircuit, ValRel]
  | none :: _, _, _, _, _, _, _, _ => by simp [evalShortCircuit]
  | some e :: rest, isAnd, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP.1 hV
    simp only [evalShortCircuit]
    cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
    | error e1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
      | ok _ => simp [h1, h2] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
      | error _ => simp [h1, h2] at hE
      | ok p2 =>
        simp only [h1, h2] at hE; rcases hE with ⟨hVE, hS1, hS2⟩
        simp only [bind, Except.bind, hS1, hS2, valRel_isTruthy hVE]
        by_cases hA : (isAnd && !p2.1.isTruthy) = true
        · simp [hA, ValRel]
        · simp only [hA]
          by_cases hB : (!isAnd && p2.1.isTruthy) = true
          · simp [hB, ValRel]
          · simp only [hB]
            exact evalShortCircuit_rel fnEnv taskDone rest isAnd envOpt envOrig stOpt stOrig hP.2 hV

end

/-! #### Pure Expression Wrappers, `HeapDimsPreserved`, `PhiExt` & `BufMaskOk` Lemmas -/

theorem evalIntExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {e : Expr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (hP : isPureExpr e = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalIntExpr fnEnv taskDone envOpt stOpt e, evalIntExpr fnEnv taskDone envOrig stOrig e with
    | .ok (n1, s1), .ok (n2, s2) => n1 = n2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  have hE := evalExpr_rel fnEnv taskDone e envOpt envOrig stOpt stOrig hP hV
  unfold evalIntExpr
  cases h1 : evalExpr fnEnv taskDone envOpt stOpt e with
  | error e1 =>
    cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
    | error e2 => simp only [h1, h2] at hE; simp [bind, Except.bind, hE]
    | ok _ => simp [h1, h2] at hE
  | ok p1 =>
    cases h2 : evalExpr fnEnv taskDone envOrig stOrig e with
    | error _ => simp [h1, h2] at hE
    | ok p2 =>
      simp only [h1, h2] at hE; rcases hE with ⟨hVE, hS1, hS2⟩
      rcases p1 with ⟨v1, s1⟩; rcases p2 with ⟨v2, s2⟩
      dsimp only at hVE hS1 hS2
      simp only [bind, Except.bind]
      cases v1 <;> cases v2 <;> simp [ValRel] at hVE ⊢
      exact ⟨hVE, hS1, hS2⟩

theorem evalOptIntExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {oe : Option Expr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState} (defVal : Int)
    (hP : isPureOptExpr oe = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalOptIntExpr fnEnv taskDone envOpt stOpt oe defVal,
          evalOptIntExpr fnEnv taskDone envOrig stOrig oe defVal with
    | .ok (n1, s1), .ok (n2, s2) => n1 = n2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  cases oe with
  | none => simp [evalOptIntExpr]
  | some e => exact evalIntExpr_rel fnEnv taskDone hP hV

theorem evalIntervalExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {iv : IntervalExpr} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalIntervalExpr fnEnv taskDone envOpt stOpt iv,
          evalIntervalExpr fnEnv taskDone envOrig stOrig iv with
    | .ok (i1, s1), .ok (i2, s2) => i1 = i2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalIntervalExpr
  cases hMin : iv.min with
  | none => rfl
  | some loE =>
    cases hMax : iv.max with
    | none => rfl
    | some hiE =>
      simp only [hMin, hMax, isPureOptExpr] at hP
      simp only [bind, Except.bind]
      have hLo := evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hV
      cases h1 : evalIntExpr fnEnv taskDone envOpt stOpt loE with
      | error e1 =>
        cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig loE with
        | error e2 => simp only [h1, h2] at hLo; exact hLo
        | ok _ => simp [h1, h2] at hLo
      | ok p1 =>
        cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig loE with
        | error _ => simp [h1, h2] at hLo
        | ok p2 =>
          simp only [h1, h2] at hLo; rcases hLo with ⟨hLoEq, hS1, hS2⟩
          simp only [hS1, hS2]
          have hHi := evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.2 hV
          cases h3 : evalIntExpr fnEnv taskDone envOpt stOpt hiE with
          | error e1 =>
            cases h4 : evalIntExpr fnEnv taskDone envOrig stOrig hiE with
            | error e2 => simp only [h3, h4] at hHi; exact hHi
            | ok _ => simp [h3, h4] at hHi
          | ok q1 =>
            cases h4 : evalIntExpr fnEnv taskDone envOrig stOrig hiE with
            | error _ => simp [h3, h4] at hHi
            | ok q2 =>
              simp only [h3, h4] at hHi; rcases hHi with ⟨hHiEq, hT1, hT2⟩
              exact ⟨by rw [hLoEq, hHiEq], hT1, hT2⟩

theorem evalIntervalExprWithDefault_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) {iv : IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (defIv : Interval)
    (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalIntervalExprWithDefault fnEnv taskDone envOpt stOpt iv defIv,
          evalIntervalExprWithDefault fnEnv taskDone envOrig stOrig iv defIv with
    | .ok (i1, s1), .ok (i2, s2) => i1 = i2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalIntervalExprWithDefault
  have hLo := evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
    (stOpt := stOpt) (stOrig := stOrig) defIv.min hP.1 hV
  cases h1 : evalOptIntExpr fnEnv taskDone envOpt stOpt iv.min defIv.min with
  | error e1 =>
    cases h2 : evalOptIntExpr fnEnv taskDone envOrig stOrig iv.min defIv.min with
    | error e2 => simp only [h1, h2] at hLo; simp [bind, Except.bind, hLo]
    | ok _ => simp [h1, h2] at hLo
  | ok p1 =>
    cases h2 : evalOptIntExpr fnEnv taskDone envOrig stOrig iv.min defIv.min with
    | error _ => simp [h1, h2] at hLo
    | ok p2 =>
      simp only [h1, h2] at hLo; rcases hLo with ⟨hLoEq, hS1, hS2⟩
      simp only [bind, Except.bind, hS1, hS2]
      have hHi := evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) defIv.max hP.2 hV
      cases h3 : evalOptIntExpr fnEnv taskDone envOpt stOpt iv.max defIv.max with
      | error e1 =>
        cases h4 : evalOptIntExpr fnEnv taskDone envOrig stOrig iv.max defIv.max with
        | error e2 => simp only [h3, h4] at hHi; exact hHi
        | ok _ => simp [h3, h4] at hHi
      | ok q1 =>
        cases h4 : evalOptIntExpr fnEnv taskDone envOrig stOrig iv.max defIv.max with
        | error _ => simp [h3, h4] at hHi
        | ok q2 =>
          simp only [h3, h4] at hHi; rcases hHi with ⟨hHiEq, hT1, hT2⟩
          exact ⟨by rw [hLoEq, hHiEq], hT1, hT2⟩

theorem evalOptIntervalExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) {iv : IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState}
    (hP : isPureIntervalExpr iv = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalOptIntervalExpr fnEnv taskDone envOpt stOpt iv,
          evalOptIntervalExpr fnEnv taskDone envOrig stOrig iv with
    | .ok (p1, s1), .ok (p2, s2) => p1 = p2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  rcases iv with ⟨min?, max?⟩
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalOptIntervalExpr
  simp only [bind, Except.bind]
  cases min? with
  | none =>
    cases max? with
    | none => exact ⟨rfl, rfl, rfl⟩
    | some eMax =>
      dsimp only
      have hE := evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.2 hV
      cases h1 : evalIntExpr fnEnv taskDone envOpt stOpt eMax with
      | error e1 =>
        cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig eMax with
        | error e2 => simp only [h1, h2] at hE; exact hE
        | ok _ => simp [h1, h2] at hE
      | ok q1 =>
        cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig eMax with
        | error _ => simp [h1, h2] at hE
        | ok q2 =>
          simp only [h1, h2] at hE; rcases hE with ⟨hEq, hS1, hS2⟩
          exact ⟨by rw [hEq], hS1, hS2⟩
  | some eMin =>
    dsimp only
    have hE1 := evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) hP.1 hV
    cases h1 : evalIntExpr fnEnv taskDone envOpt stOpt eMin with
    | error e1 =>
      cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig eMin with
      | error e2 => simp only [h1, h2] at hE1; exact hE1
      | ok _ => simp [h1, h2] at hE1
    | ok p1 =>
      cases h2 : evalIntExpr fnEnv taskDone envOrig stOrig eMin with
      | error _ => simp [h1, h2] at hE1
      | ok p2 =>
        simp only [h1, h2] at hE1; rcases hE1 with ⟨hLoEq, hS1, hS2⟩
        cases max? with
        | none => dsimp only; exact ⟨by rw [hLoEq], hS1, hS2⟩
        | some eMax =>
          dsimp only; rw [hS1, hS2]
          have hE2 := evalIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.2 hV
          cases h3 : evalIntExpr fnEnv taskDone envOpt stOpt eMax with
          | error e1 =>
            cases h4 : evalIntExpr fnEnv taskDone envOrig stOrig eMax with
            | error e2 => simp only [h3, h4] at hE2; exact hE2
            | ok _ => simp [h3, h4] at hE2
          | ok q1 =>
            cases h4 : evalIntExpr fnEnv taskDone envOrig stOrig eMax with
            | error _ => simp [h3, h4] at hE2
            | ok q2 =>
              simp only [h3, h4] at hE2; rcases hE2 with ⟨hHiEq, hT1, hT2⟩
              exact ⟨by rw [hLoEq, hHiEq], hT1, hT2⟩

theorem evalOptIntervalList_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) {bounds : List IntervalExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState}
    (hP : bounds.all isPureIntervalExpr = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalOptIntervalList fnEnv taskDone envOpt stOpt bounds,
          evalOptIntervalList fnEnv taskDone envOrig stOrig bounds with
    | .ok (bs1, s1), .ok (bs2, s2) => bs1 = bs2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold evalOptIntervalList
  suffices ∀ (xs : List IntervalExpr) (acc : List (Option Int × Option Int)),
      xs.all isPureIntervalExpr = true →
      match xs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv taskDone envOpt s iv; .ok (a ++ [p], s')) (acc, stOpt),
            xs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv taskDone envOrig s iv; .ok (a ++ [p], s')) (acc, stOrig) with
      | .ok (bs1, s1), .ok (bs2, s2) => bs1 = bs2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False from this bounds [] hP
  intro xs; induction xs with
  | nil => intro acc _; simp [pure, Except.pure]
  | cons iv rest ih =>
    intro acc hp
    simp only [List.all_cons, Bool.and_eq_true] at hp
    simp only [List.foldlM_cons, bind, Except.bind]
    have hIv := evalOptIntervalExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) hp.1 hV
    cases h1 : evalOptIntervalExpr fnEnv taskDone envOpt stOpt iv with
    | error e1 =>
      cases h2 : evalOptIntervalExpr fnEnv taskDone envOrig stOrig iv with
      | error e2 => simp only [h1, h2] at hIv; exact hIv
      | ok _ => simp [h1, h2] at hIv
    | ok p1 =>
      cases h2 : evalOptIntervalExpr fnEnv taskDone envOrig stOrig iv with
      | error _ => simp [h1, h2] at hIv
      | ok p2 =>
        simp only [h1, h2] at hIv; rcases hIv with ⟨hEq, hS1, hS2⟩
        simp only [hEq, hS1, hS2]
        exact ih (acc ++ [p2.1]) hp.2

theorem evalDimExpr_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) {d : DimExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (defS defF : Int)
    (hP : isPureDimExpr d = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalDimExpr fnEnv taskDone envOpt stOpt d defS defF,
          evalDimExpr fnEnv taskDone envOrig stOrig d defS defF with
    | .ok (d1, s1), .ok (d2, s2) => d1 = d2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold isPureDimExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalDimExpr
  have hIv := evalIntervalExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
    (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hV
  cases h1 : evalIntervalExpr fnEnv taskDone envOpt stOpt d.bounds with
  | error e1 =>
    cases h2 : evalIntervalExpr fnEnv taskDone envOrig stOrig d.bounds with
    | error e2 => simp only [h1, h2] at hIv; simp [bind, Except.bind, hIv]
    | ok _ => simp [h1, h2] at hIv
  | ok p1 =>
    cases h2 : evalIntervalExpr fnEnv taskDone envOrig stOrig d.bounds with
    | error _ => simp [h1, h2] at hIv
    | ok p2 =>
      simp only [h1, h2] at hIv; rcases hIv with ⟨hIvEq, hS1, hS2⟩
      simp only [bind, Except.bind, hS1, hS2]
      have hSt := evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) defS hP.1.2 hV
      cases h3 : evalOptIntExpr fnEnv taskDone envOpt stOpt d.stride defS with
      | error e1 =>
        cases h4 : evalOptIntExpr fnEnv taskDone envOrig stOrig d.stride defS with
        | error e2 => simp only [h3, h4] at hSt; exact hSt
        | ok _ => simp [h3, h4] at hSt
      | ok q1 =>
        cases h4 : evalOptIntExpr fnEnv taskDone envOrig stOrig d.stride defS with
        | error _ => simp [h3, h4] at hSt
        | ok q2 =>
          simp only [h3, h4] at hSt; rcases hSt with ⟨hStEq, hT1, hT2⟩
          simp only [hT1, hT2]
          have hFo := evalOptIntExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) defF hP.2 hV
          cases h5 : evalOptIntExpr fnEnv taskDone envOpt stOpt d.foldFactor defF with
          | error e1 =>
            cases h6 : evalOptIntExpr fnEnv taskDone envOrig stOrig d.foldFactor defF with
            | error e2 => simp only [h5, h6] at hFo; exact hFo
            | ok _ => simp [h5, h6] at hFo
          | ok r1 =>
            cases h6 : evalOptIntExpr fnEnv taskDone envOrig stOrig d.foldFactor defF with
            | error _ => simp [h5, h6] at hFo
            | ok r2 =>
              simp only [h5, h6] at hFo; rcases hFo with ⟨hFoEq, hU1, hU2⟩
              exact ⟨by rw [hIvEq, hStEq, hFoEq], hU1, hU2⟩

theorem evalDimExprs_rel {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv)
    (taskDone : TaskId → Bool) {dims : List DimExpr} {envOpt envOrig : Env}
    {stOpt stOrig : RuntimeState} (defS defF : Int)
    (hP : dims.all isPureDimExpr = true)
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True
      | some r₁, some r₂ => ValRel φ r₁ r₂
      | _, _ => False) :
    match evalDimExprs fnEnv taskDone envOpt stOpt dims defS defF,
          evalDimExprs fnEnv taskDone envOrig stOrig dims defS defF with
    | .ok (ds1, s1), .ok (ds2, s2) => ds1 = ds2 ∧ s1 = stOpt ∧ s2 = stOrig
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold evalDimExprs
  suffices ∀ (xs : List DimExpr) (acc : List DimVal),
      xs.all isPureDimExpr = true →
      match xs.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv taskDone envOpt s d defS defF; .ok (a ++ [dv], s')) (acc, stOpt),
            xs.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv taskDone envOrig s d defS defF; .ok (a ++ [dv], s')) (acc, stOrig) with
      | .ok (ds1, s1), .ok (ds2, s2) => ds1 = ds2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2
      | _, _ => False from this dims [] hP
  intro xs; induction xs with
  | nil => intro acc _; simp [pure, Except.pure]
  | cons d rest ih =>
    intro acc hp
    simp only [List.all_cons, Bool.and_eq_true] at hp
    simp only [List.foldlM_cons, bind, Except.bind]
    have hD := evalDimExpr_rel fnEnv taskDone (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) defS defF hp.1 hV
    cases h1 : evalDimExpr fnEnv taskDone envOpt stOpt d defS defF with
    | error e1 =>
      cases h2 : evalDimExpr fnEnv taskDone envOrig stOrig d defS defF with
      | error e2 => simp only [h1, h2] at hD; exact hD
      | ok _ => simp [h1, h2] at hD
    | ok p1 =>
      cases h2 : evalDimExpr fnEnv taskDone envOrig stOrig d defS defF with
      | error _ => simp [h1, h2] at hD
      | ok p2 =>
        simp only [h1, h2] at hD; rcases hD with ⟨hEq, hS1, hS2⟩
        simp only [hEq, hS1, hS2]
        exact ih (acc ++ [p2.1]) hp.2

theorem buildMakeBufferVal_rel {φ : AllocId → Option AllocId}
    {baseOpt? baseOrig? : Option RuntimeVal} (es : Int) (dims : List DimVal)
    (hBase : match baseOpt?, baseOrig? with
      | none, none => True
      | some v1, some v2 => ValRel φ v1 v2
      | _, _ => False) :
    match buildMakeBufferVal baseOpt? es dims, buildMakeBufferVal baseOrig? es dims with
    | .ok b1, .ok b2 => BufRel φ b1 b2
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold buildMakeBufferVal
  cases baseOpt? with
  | none =>
    cases baseOrig? with
    | none => exact ⟨rfl, rfl, rfl, trivial⟩
    | some _ => cases hBase
  | some v1 =>
    cases baseOrig? with
    | none => cases hBase
    | some v2 =>
      cases v1 with
      | int n1 =>
        cases v2 with
        | int n2 =>
          simp only [ValRel] at hBase; subst hBase
          by_cases hn : n1 = 0
          · subst hn; exact ⟨rfl, rfl, rfl, trivial⟩
          · simp [hn]
        | _ => cases hBase
      | buf _ => cases v2 with | buf _ => rfl | _ => cases hBase
      | task _ => cases v2 with | task _ => rfl | _ => cases hBase
      | ptr p1 =>
        cases v2 with
        | ptr p2 =>
          cases p1 with
          | none =>
            cases p2 with
            | none => exact ⟨rfl, rfl, rfl, trivial⟩
            | some _ => cases hBase
          | some q1 =>
            cases p2 with
            | none => cases hBase
            | some q2 =>
              simp only [ValRel] at hBase
              exact ⟨rfl, rfl, by rw [hBase.1], hBase.2⟩
        | _ => cases hBase

/-- Heap metadata preservation across a pure-sequential execution step: every allocation
    that already existed in `h` retains its dimensions, element size, storage type, and
    liveness in `h'`. (Allocations created and freed *within* the step did not exist in `h`.) -/
def HeapMetaPreserved (h h' : Heap) : Prop :=
  ∀ id a, h.get? id = some a →
    ∃ a', h'.get? id = some a' ∧
      a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
      a'.storage = a.storage ∧ a'.alive = a.alive

theorem heapMetaPreserved_refl (h : Heap) : HeapMetaPreserved h h :=
  fun _ a ha => ⟨a, ha, rfl, rfl, rfl, rfl⟩

theorem heapMetaPreserved_trans {h₁ h₂ h₃ : Heap}
    (h12 : HeapMetaPreserved h₁ h₂) (h23 : HeapMetaPreserved h₂ h₃) :
    HeapMetaPreserved h₁ h₃ := by
  intro id a ha
  obtain ⟨a₂, ha₂, hd₂, he₂, hs₂, hal₂⟩ := h12 id a ha
  obtain ⟨a₃, ha₃, hd₃, he₃, hs₃, hal₃⟩ := h23 id a₂ ha₂
  exact ⟨a₃, ha₃, hd₃.trans hd₂, he₃.trans he₂, hs₃.trans hs₂, hal₃.trans hal₂⟩

theorem heapMetaPreserved_length_le {h h' : Heap} (hM : HeapMetaPreserved h h') :
    h.allocs.length ≤ h'.allocs.length := by
  cases hLen : h.allocs.length with
  | zero => exact Nat.zero_le _
  | succ n =>
    have hLt : n < h.allocs.length := by omega
    have hG : h.get? ⟨n⟩ = some h.allocs[n] := List.getElem?_eq_getElem hLt
    obtain ⟨a', ha', _, _, _, _⟩ := hM ⟨n⟩ h.allocs[n] hG
    unfold Heap.get? at ha'
    have hLt' : n < h'.allocs.length := (List.getElem?_eq_some_iff.mp ha').1
    omega

theorem heapMetaPreserved_writeBuf {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hw : h.writeBuf b c v = some h') : HeapMetaPreserved h h' := by
  intro id a ha
  unfold Heap.writeBuf at hw
  split at hw
  · simp at hw
  · cases hb : b.backing <;> simp [hb] at hw
    rename_i idW
    cases hgW : h.get? idW with
    | none => simp [hgW] at hw
    | some aW =>
      simp only [hgW] at hw
      split at hw
      · simp only [Option.some.injEq] at hw; subst h'
        unfold Heap.get? at ha ⊢
        by_cases hEqId : idW.id = id.id
        · have hLtW : idW.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hgW).1
          rw [← hEqId, List.getElem?_set_self hLtW]
          have hEqA : a = aW := Option.some.inj (by rw [← ha, ← hEqId]; exact hgW)
          exact ⟨aW.write (b.toAllocCoord c) v, rfl,
            by simp [Alloc.write, hEqA], by simp [Alloc.write, hEqA],
            by simp [Alloc.write, hEqA], by simp [Alloc.write, hEqA]⟩
        · rw [List.getElem?_set_ne hEqId]
          exact ⟨a, ha, rfl, rfl, rfl, rfl⟩
      · simp at hw

theorem heapMetaPreserved_freeIfAlive_of_ge {h h' : Heap} {id : AllocId}
    (hM : HeapMetaPreserved h h') (hGe : h.allocs.length ≤ id.id) :
    HeapMetaPreserved h (h'.freeIfAlive id) := by
  intro j a hj
  have hLt : j.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hj).1
  have hNe : id.id ≠ j.id := by omega
  obtain ⟨a', ha', hD, hE, hS, hA⟩ := hM j a hj
  refine ⟨a', ?_, hD, hE, hS, hA⟩
  unfold Heap.get? at ha'
  unfold Heap.freeIfAlive Heap.get?
  cases hG : h'.allocs[id.id]? with
  | none => exact ha'
  | some aF =>
    cases hAl : aF.alive <;> simp [hAl, List.getElem?_set_ne hNe, ha']

theorem bufMaskOk_of_heapMetaPreserved {mask : AllocId → Coord → Prop} {h h' : Heap}
    (hFresh : ∀ id : AllocId, h.allocs.length ≤ id.id → ∀ k, mask id k)
    (hM : HeapMetaPreserved h h') {b : BufferVal} (hB : BufMaskOk mask h b) :
    BufMaskOk mask h' b := by
  intro id a' hBk hG' c hC
  by_cases hLt : id.id < h.allocs.length
  · have hG : h.get? id = some h.allocs[id.id] := List.getElem?_eq_getElem hLt
    obtain ⟨a'', ha'', hDims, _, _, _⟩ := hM id _ hG
    have hEq : a' = a'' := Option.some.inj (hG'.symm.trans ha'')
    rw [hEq, hDims]
    exact hB id _ hBk hG c hC
  · exact hFresh id (Nat.le_of_not_lt hLt) _

theorem bufMaskOk_of_unmasked {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hU : ∀ id, b.backing = .alloc id → ∀ k, mask id k) :
    BufMaskOk mask h b :=
  fun id _ hBk _ _ _ => hU id hBk _

/-- Monotone extension of `φ`: preserves all existing mappings, and any newly mapped pair lies
    strictly beyond the old heap lengths. -/
def PhiExt (hOpt hOrig : Heap) (φ φ' : AllocId → Option AllocId) : Prop :=
  (∀ id1 id2, φ id1 = some id2 → φ' id1 = some id2) ∧
  (∀ id1 id2, φ' id1 = some id2 → φ id1 = some id2 ∨
    (hOpt.allocs.length ≤ id1.id ∧ hOrig.allocs.length ≤ id2.id))

theorem phiExt_refl (hOpt hOrig : Heap) (φ : AllocId → Option AllocId) :
    PhiExt hOpt hOrig φ φ :=
  ⟨fun _ _ h => h, fun _ _ h => Or.inl h⟩

theorem phiExt_trans {hOpt₁ hOrig₁ hOpt₂ hOrig₂ : Heap} {φ₁ φ₂ φ₃ : AllocId → Option AllocId}
    (hLenOpt : hOpt₁.allocs.length ≤ hOpt₂.allocs.length)
    (hLenOrig : hOrig₁.allocs.length ≤ hOrig₂.allocs.length)
    (h12 : PhiExt hOpt₁ hOrig₁ φ₁ φ₂) (h23 : PhiExt hOpt₂ hOrig₂ φ₂ φ₃) :
    PhiExt hOpt₁ hOrig₁ φ₁ φ₃ := by
  refine ⟨fun i1 i2 h => h23.1 i1 i2 (h12.1 i1 i2 h), fun i1 i2 h => ?_⟩
  rcases h23.2 i1 i2 h with h2 | ⟨hL1, hL2⟩
  · exact h12.2 i1 i2 h2
  · exact Or.inr ⟨Nat.le_trans hLenOpt hL1, Nat.le_trans hLenOrig hL2⟩

theorem backingRel_of_phiExt {hOpt hOrig : Heap} {φ φ' : AllocId → Option AllocId}
    (hExt : PhiExt hOpt hOrig φ φ') {bk1 bk2 : BufBacking} (h : BackingRel φ bk1 bk2) :
    BackingRel φ' bk1 bk2 := by
  cases bk1 <;> cases bk2 <;> simp only [BackingRel] at h ⊢
  · exact hExt.1 _ _ h
  · exact h

theorem bufRel_of_phiExt {hOpt hOrig : Heap} {φ φ' : AllocId → Option AllocId}
    (hExt : PhiExt hOpt hOrig φ φ') {b1 b2 : BufferVal} (h : BufRel φ b1 b2) :
    BufRel φ' b1 b2 :=
  ⟨h.1, h.2.1, h.2.2.1, backingRel_of_phiExt hExt h.2.2.2⟩

theorem valRel_of_phiExt {hOpt hOrig : Heap} {φ φ' : AllocId → Option AllocId}
    (hExt : PhiExt hOpt hOrig φ φ') {r1 r2 : RuntimeVal} (h : ValRel φ r1 r2) :
    ValRel φ' r1 r2 := by
  cases r1 with
  | int _ => cases r2 with | int _ => exact h | _ => cases h
  | task _ => cases r2 with | task _ => exact h | _ => cases h
  | buf _ => cases r2 with | buf _ => exact bufRel_of_phiExt hExt h | _ => cases h
  | ptr p1 =>
    cases r2 with
    | ptr p2 =>
      cases p1 <;> cases p2 <;> simp only [ValRel] at h ⊢
      exact ⟨h.1, backingRel_of_phiExt hExt h.2⟩
    | _ => cases h

theorem envRel_of_step {n₀ : Nat} {φ φ' : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt hOpt' hOrig : Heap} {envOpt envOrig : Env}
    (hn0 : n₀ ≤ hOpt.allocs.length)
    (hFresh : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, mask id k)
    (hExt : PhiExt hOpt hOrig φ φ') (hM : HeapMetaPreserved hOpt hOpt')
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    EnvRel n₀ φ' mask tracked hOpt' envOpt envOrig where
  val_rel := fun v => by
    have hv := hE.val_rel v
    cases h1 : envOpt v <;> cases h2 : envOrig v <;> simp only [h1, h2] at hv ⊢
    exact valRel_of_phiExt hExt hv
  mask_ok := fun v b hv => bufMaskOk_of_heapMetaPreserved hFresh hM (hE.mask_ok v b hv)
  tracked_ok := hE.tracked_ok
  range_ok := hE.range_ok
  init_live := fun v rv id a' hv hHas hLt hG' => by
    have hLtOpt : id.id < hOpt.allocs.length := Nat.lt_of_lt_of_le hLt hn0
    have hG : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLtOpt
    obtain ⟨a'', ha'', _, _, _, hAl⟩ := hM id _ hG
    have hEq : a' = a'' := Option.some.inj (hG'.symm.trans ha'')
    rw [hEq, hAl]
    exact hE.init_live v rv id _ hv hHas hLt hG

theorem bufRel_clone {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2) :
    BufRel φ b1.clone b2.clone := h

theorem bufRel_cropDim {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
    (d : Nat) (lo hi : Int) : BufRel φ (b1.cropDim d lo hi) (b2.cropDim d lo hi) := by
  rcases b1 with ⟨bk1, es1, ds1, cm1⟩; rcases b2 with ⟨bk2, es2, ds2, cm2⟩
  rcases h with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.cropDim
  split
  · refine ⟨rfl, rfl, rfl, ?_⟩
    dsimp only; split
    · trivial
    · exact hBk
  · exact ⟨rfl, rfl, rfl, hBk⟩

theorem bufRel_cropBuffer {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
    (bounds : List (Option Int × Option Int)) : BufRel φ (b1.cropBuffer bounds) (b2.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (c1 c2 : BufferVal),
      BufRel φ c1 c2 →
      BufRel φ (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur) c1)
        (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur) c2) from
    this (bounds.zipIdx) b1 b2 h
  intro xs; induction xs with
  | nil => intro _ _ hc; exact hc
  | cons hd rest ih =>
    intro c1 c2 hc
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨⟨lo?, hi?⟩, d⟩
    split
    · have hDim : c1.dim d = c2.dim d := by simp [BufferVal.dim, hc.2.1]
      rw [hDim]; exact bufRel_cropDim hc d _ _
    · exact hc

theorem bufRel_sliceDim {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
    (d : Nat) (atVal : Int) : BufRel φ (b1.sliceDim d atVal) (b2.sliceDim d atVal) := by
  rcases b1 with ⟨bk1, es1, ds1, cm1⟩; rcases b2 with ⟨bk2, es2, ds2, cm2⟩
  rcases h with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.sliceDim
  split
  · refine ⟨rfl, rfl, rfl, ?_⟩
    dsimp only; split
    · exact hBk
    · trivial
  · exact ⟨rfl, rfl, rfl, hBk⟩

theorem bufRel_sliceBuffer {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
    (atCoords : List (Option Int)) : BufRel φ (b1.sliceBuffer atCoords) (b2.sliceBuffer atCoords) := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (c1 c2 : BufferVal),
      BufRel φ c1 c2 →
      BufRel φ (xs.foldl (fun cur (at?, d) => match at? with | some v => cur.sliceDim d v | none => cur) c1)
        (xs.foldl (fun cur (at?, d) => match at? with | some v => cur.sliceDim d v | none => cur) c2) from
    this (atCoords.zipIdx).reverse b1 b2 h
  intro xs; induction xs with
  | nil => intro _ _ hc; exact hc
  | cons hd rest ih =>
    intro c1 c2 hc
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨at?, d⟩
    cases at? with
    | none => exact hc
    | some v => exact bufRel_sliceDim hc d v

theorem bufRel_transpose {φ : AllocId → Option AllocId} {b1 b2 : BufferVal} (h : BufRel φ b1 b2)
    (perm : List (Option Nat)) : BufRel φ (b1.transpose perm) (b2.transpose perm) := by
  rcases b1 with ⟨bk1, es1, ds1, cm1⟩; rcases b2 with ⟨bk2, es2, ds2, cm2⟩
  rcases h with ⟨rfl, rfl, rfl, hBk⟩
  exact ⟨rfl, rfl, rfl, hBk⟩

theorem bufMaskOk_cropDim {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hM : BufMaskOk mask h b) (d : Nat) (lo hi : Int) :
    BufMaskOk mask h (b.cropDim d lo hi) := by
  unfold BufferVal.cropDim
  split
  · rename_i hd
    intro id a hBk hG c hC
    dsimp only at hBk
    split at hBk
    · cases hBk
    · have hCb : b.ContainsCoord c := by
        intro i di hdi
        by_cases hid : i = d
        · subst hid
          have hdi' : b.dims[i] = di := Option.some.inj (by rw [← List.getElem?_eq_getElem hd, hdi])
          have hNew := hC i { b.dims[i] with min := max lo b.dims[i].min, max := min hi b.dims[i].max }
            (by rw [List.getElem?_set_self hd])
          rw [← hdi']
          rcases hNew with hBr | ⟨hLo, hHi⟩
          · exact Or.inl hBr
          · exact Or.inr ⟨by dsimp only at hLo; omega, by dsimp only at hHi; omega⟩
        · have hSet : (b.dims.set d { b.dims[d] with min := max lo b.dims[d].min, max := min hi b.dims[d].max })[i]? = some di := by
            rw [List.getElem?_set_ne (Ne.symm hid)]; exact hdi
          exact hC i di hSet
      exact hM id a hBk hG c hCb
  · exact hM

theorem bufMaskOk_cropBuffer {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hM : BufMaskOk mask h b) (bounds : List (Option Int × Option Int)) :
    BufMaskOk mask h (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      BufMaskOk mask h cur →
      BufMaskOk mask h (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur) cur) from
    this (bounds.zipIdx) b hM
  intro xs; induction xs with
  | nil => intro _ hm; exact hm
  | cons hd rest ih =>
    intro cur hm
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨⟨lo?, hi?⟩, d⟩
    split
    · exact bufMaskOk_cropDim hm d _ _
    · exact hm

theorem axisExpr_sliceDim_eval_of_inRange (ae : AxisExpr) (n d : Nat) (atVal : Int) (c : Coord)
    (hRange : ∀ p ∈ ae.terms, p.1 < n) :
    (ae.sliceDim d atVal).eval c =
      ae.eval ((List.range n).map fun k =>
        if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0) := by
  set cFull : Coord := (List.range n).map fun k =>
    if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0
  have hcFull : ∀ k < n, cFull.getD k 0 =
      if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0 := by
    intro k hk
    have hLen : k < cFull.length := by simp [cFull, hk]
    simp [List.getD, cFull, hk]
  have hFold : ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
      (∀ p ∈ ts, p.1 < n) →
      (ts.foldl (fun acc (k, s) =>
        if k == d then { acc with offset := acc.offset + s * atVal }
        else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
        else { acc with terms := acc.terms ++ [(k, s)] }) acc).eval c =
      acc.eval c + ts.foldl (fun s0 (k, s) => s0 + s * cFull.getD k 0) 0 := by
    intro ts; induction ts with
    | nil => intro acc _; simp
    | cons t tr ih =>
      intro acc hts
      rcases t with ⟨k, s⟩
      have hk : k < n := hts (k, s) List.mem_cons_self
      simp only [List.foldl_cons]
      rw [ih _ (fun p hp => hts p (List.mem_cons_of_mem _ hp))]
      have hShift : ∀ (xs : List (Nat × Int)) (init : Int),
          xs.foldl (fun s0 (j, w) => s0 + w * cFull.getD j 0) init =
          init + xs.foldl (fun s0 (j, w) => s0 + w * cFull.getD j 0) 0 := by
        intro xs; induction xs with
        | nil => intro init; simp
        | cons x xr ihx =>
          intro init; rcases x with ⟨j, w⟩
          simp only [List.foldl_cons]
          rw [ihx (init + w * cFull.getD j 0), ihx (0 + w * cFull.getD j 0)]
          omega
      rw [hShift tr (0 + s * cFull.getD k 0), hcFull k hk]
      have hEvalAppend : ∀ (a : AxisExpr) (p : Nat × Int),
          ({ a with terms := a.terms ++ [p] } : AxisExpr).eval c = a.eval c + p.2 * c.getD p.1 0 := by
        intro a p; simp [AxisExpr.eval, List.foldl_append]; omega
      by_cases hkd : k = d
      · subst hkd
        simp only [beq_self_eq_true, ↓reduceIte, Nat.lt_irrefl]
        simp only [AxisExpr.eval]; omega
      · by_cases hlt : k < d
        · have hnotgt : ¬ (k > d) := by omega
          simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, hnotgt, hlt]
          rw [hEvalAppend]; dsimp only; omega
        · have hgt : k > d := by omega
          simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, hgt, hlt, hkd]
          rw [hEvalAppend]; dsimp only; omega
  unfold AxisExpr.sliceDim
  rw [hFold ae.terms ⟨ae.offset, []⟩ hRange]
  simp [AxisExpr.eval]

theorem bufMaskOk_sliceDim {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hM : BufMaskOk mask h b) (hR : BufCoordMapInRange b) (d : Nat) (atVal : Int) :
    BufMaskOk mask h (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim
  split
  · rename_i hd
    intro id a hBk hG c hC
    dsimp only at hBk
    split at hBk
    · rename_i hContAt
      set cFull : Coord := (List.range b.dims.length).map fun k =>
        if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0
      have hcFull : ∀ k < b.dims.length, cFull.getD k 0 =
          if k < d then c.getD k 0 else if k = d then atVal else c.getD (k - 1) 0 := by
        intro k hk
        simp [List.getD, cFull, hk]
      have hCb : b.ContainsCoord cFull := by
        intro i di hdi
        have hi : i < b.dims.length := (List.getElem?_eq_some_iff.mp hdi).1
        rw [hcFull i hi]
        by_cases hlt : i < d
        · simp only [hlt, ↓reduceIte]
          have hEr : (b.dims.eraseIdx d)[i]? = some di := by
            rw [List.getElem?_eraseIdx_of_lt hlt]; exact hdi
          exact hC i di hEr
        · by_cases heq : i = d
          · subst heq
            simp only [hlt, ↓reduceIte]
            have hdi' : b.dims[i] = di := Option.some.inj (by rw [← List.getElem?_eq_getElem hi, hdi])
            rw [← hdi']
            exact (DimVal.contains_iff _ _).mp hContAt
          · simp only [hlt, heq, ↓reduceIte]
            have hEr : (b.dims.eraseIdx d)[i - 1]? = some di := by
              rw [List.getElem?_eraseIdx_of_ge (by omega)]
              have : i - 1 + 1 = i := by omega
              rw [this]; exact hdi
            exact hC (i - 1) di hEr
      have hToAlloc : (CoordMap.sliceDim b.coordMap d atVal).eval c = b.toAllocCoord cFull := by
        unfold CoordMap.sliceDim CoordMap.eval BufferVal.toAllocCoord
        rw [List.map_map]
        apply List.map_congr_left
        intro ae hae
        exact axisExpr_sliceDim_eval_of_inRange ae b.dims.length d atVal c (hR ae hae)
      show mask id (foldCoord a.dims ((CoordMap.sliceDim b.coordMap d atVal).eval c))
      rw [hToAlloc]
      exact hM id a hBk hG cFull hCb
    · cases hBk
  · exact hM

theorem bufMaskOk_sliceBuffer {mask : AllocId → Coord → Prop} {h : Heap} {b : BufferVal}
    (hM : BufMaskOk mask h b) (hR : BufCoordMapInRange b) (atCoords : List (Option Int)) :
    BufMaskOk mask h (b.sliceBuffer atCoords) := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      BufMaskOk mask h cur → BufCoordMapInRange cur →
      BufMaskOk mask h (xs.foldl (fun cur (at?, d) =>
        match at? with | some v => cur.sliceDim d v | none => cur) cur) from
    this (atCoords.zipIdx).reverse b hM hR
  intro xs; induction xs with
  | nil => intro _ hm _; exact hm
  | cons hd rest ih =>
    intro cur hm hr
    simp only [List.foldl_cons]
    apply ih
    · rcases hd with ⟨at?, d⟩
      cases at? with
      | none => exact hm
      | some v => exact bufMaskOk_sliceDim hm hr d v
    · rcases hd with ⟨at?, d⟩
      cases at? with
      | none => exact hr
      | some v => exact bufCoordMapInRange_sliceDim hr d v

theorem backing_of_cropDim (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).backing = b.backing ∨ (b.cropDim d lo hi).backing = .none := by
  unfold BufferVal.cropDim; split
  · dsimp only; split <;> [exact Or.inr rfl; exact Or.inl rfl]
  · exact Or.inl rfl

theorem backing_of_cropBuffer (b : BufferVal) (bounds : List (Option Int × Option Int)) :
    (b.cropBuffer bounds).backing = b.backing ∨ (b.cropBuffer bounds).backing = .none := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      cur.backing = b.backing ∨ cur.backing = .none →
      (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur) cur).backing = b.backing ∨
      (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur) cur).backing = .none from
    this (bounds.zipIdx) b (Or.inl rfl)
  intro xs; induction xs with
  | nil => intro _ hc; exact hc
  | cons hd rest ih =>
    intro cur hc
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨⟨lo?, hi?⟩, d⟩
    split
    · rcases backing_of_cropDim cur d _ _ with h1 | h2
      · rw [h1]; exact hc
      · exact Or.inr h2
    · exact hc

theorem backing_of_sliceDim (b : BufferVal) (d : Nat) (atVal : Int) :
    (b.sliceDim d atVal).backing = b.backing ∨ (b.sliceDim d atVal).backing = .none := by
  unfold BufferVal.sliceDim; split
  · dsimp only; split <;> [exact Or.inl rfl; exact Or.inr rfl]
  · exact Or.inl rfl

theorem backing_of_sliceBuffer (b : BufferVal) (atCoords : List (Option Int)) :
    (b.sliceBuffer atCoords).backing = b.backing ∨ (b.sliceBuffer atCoords).backing = .none := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      cur.backing = b.backing ∨ cur.backing = .none →
      (xs.foldl (fun cur (at?, d) => match at? with | some v => cur.sliceDim d v | none => cur) cur).backing = b.backing ∨
      (xs.foldl (fun cur (at?, d) => match at? with | some v => cur.sliceDim d v | none => cur) cur).backing = .none from
    this (atCoords.zipIdx).reverse b (Or.inl rfl)
  intro xs; induction xs with
  | nil => intro _ hc; exact hc
  | cons hd rest ih =>
    intro cur hc
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨at?, d⟩
    cases at? with
    | none => exact hc
    | some v =>
      rcases backing_of_sliceDim cur d v with h1 | h2
      · rw [h1]; exact hc
      · exact Or.inr h2

theorem backing_of_transpose (b : BufferVal) (perm : List (Option Nat)) :
    (b.transpose perm).backing = b.backing := rfl

theorem backing_of_makeBuffer {baseVal? : Option RuntimeVal} {es : Int} {dims : List DimVal}
    {buf : BufferVal} (h : buildMakeBufferVal baseVal? es dims = .ok buf) :
    buf.backing = .none ∨ ∃ p, baseVal? = some (.ptr (some p)) ∧ buf.backing = p.backing := by
  unfold buildMakeBufferVal at h
  cases baseVal? with
  | none => simp only [Except.ok.injEq] at h; subst buf; exact Or.inl rfl
  | some bv =>
    cases bv with
    | int n =>
      by_cases hn : n = 0
      · subst hn; simp only [Except.ok.injEq] at h; subst buf; exact Or.inl rfl
      · simp [hn] at h
    | ptr p? =>
      cases p? with
      | none => simp only [Except.ok.injEq] at h; subst buf; exact Or.inl rfl
      | some p => simp only [Except.ok.injEq] at h; subst buf; exact Or.inr ⟨p, rfl, rfl⟩
    | _ => simp at h

/- Pure expression evaluation cannot fabricate an `AllocId` not reachable through mentioned variables. -/
mutual

theorem evalExpr_noAllocId (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) (targetId : AllocId) :
    ∀ (e : Expr) (env : Env) (st st' : RuntimeState) (rv : RuntimeVal),
      isPureExpr e = true →
      (∀ v rv0, env v = some rv0 → exprMentionsVar v e = true → ¬ ValHasAllocId targetId rv0) →
      evalExpr fnEnv taskDone env st e = .ok (rv, st') →
      ¬ ValHasAllocId targetId rv
  | .var sym, env, _, _, rv, _, hNo, hEv => by
    simp only [evalExpr] at hEv
    cases hv : env sym with
    | none => simp [hv] at hEv
    | some v0 =>
      simp only [hv, Except.ok.injEq, Prod.mk.injEq] at hEv
      rcases hEv with ⟨rfl, _⟩
      exact hNo sym v0 hv (by simp [exprMentionsVar])
  | .bufField _ _, _, _, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv; split at hEv
    · simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact False.elim
    · cases hEv
  | .const _, _, _, _, _, _, _, hEv => by
    simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; exact False.elim
  | .constBuf cb, _, _, _, _, _, _, hEv => by
    simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; simp [ValHasAllocId, BufferVal.ofConst]
  | .letE lets body, env, st, st', rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    simp only [evalExpr] at hEv
    cases hL : evalLetExprBindings fnEnv taskDone env st lets with
    | error _ => simp [hL, bind, Except.bind] at hEv
    | ok p =>
      simp only [hL, bind, Except.bind] at hEv
      have hNoLets : ∀ v rv0, env v = some rv0 → exprMentionsVarLets v lets = true → ¬ ValHasAllocId targetId rv0 := by
        intro v rv0 hv hm
        exact hNo v rv0 hv (by simp [exprMentionsVar, hm])
      have hNoEnv' := evalLetExprBindings_noAllocId fnEnv taskDone targetId lets env st p.1 p.2 hP.1 hNoLets hL
      apply evalExpr_noAllocId fnEnv taskDone targetId body p.1 p.2 st' rv hP.2 _ hEv
      intro v rv0 hv0 hmB
      rcases hNoEnv' v rv0 hv0 with hNew | ⟨hNotBound, hOld⟩
      · exact hNew
      · apply hNo v rv0 hOld
        simp [exprMentionsVar, hmB]
  | .binOp op a b, env, st, _, rv, _, _, hEv => by
    simp only [evalExpr] at hEv
    cases h1 : evalExpr fnEnv taskDone env st a with | error _ => simp [h1, bind, Except.bind] at hEv | ok p1 =>
    simp only [h1, bind, Except.bind] at hEv
    cases h2 : evalExpr fnEnv taskDone env p1.2 b with | error _ => simp [h2] at hEv | ok p2 =>
    simp only [h2] at hEv
    cases h3 : evalBinOp op p1.1 p2.1 with | error _ => simp [h3] at hEv | ok r =>
    simp only [h3, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
    have hIsInt : ∃ n, r = .int n := by
      unfold evalBinOp at h3
      split at h3 <;> cases h3 <;> exact ⟨_, rfl⟩
    rcases hIsInt with ⟨n, rfl⟩; exact False.elim
  | .not a, env, st, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv
    cases h1 : evalExpr fnEnv taskDone env st a with | error _ => simp [h1, bind, Except.bind] at hEv | ok p1 =>
    simp only [h1, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; exact False.elim
  | .select c t f, env, st, st', rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    simp only [evalExpr] at hEv
    cases h1 : evalExpr fnEnv taskDone env st c with | error _ => simp [h1, bind, Except.bind] at hEv | ok p1 =>
    simp only [h1, bind, Except.bind] at hEv
    split at hEv
    · exact evalExpr_noAllocId fnEnv taskDone targetId t env p1.2 st' rv hP.1.2
        (fun v rv0 hv hm => hNo v rv0 hv (by simp [exprMentionsVar, hm])) hEv
    · exact evalExpr_noAllocId fnEnv taskDone targetId f env p1.2 st' rv hP.2
        (fun v rv0 hv hm => hNo v rv0 hv (by simp [exprMentionsVar, hm])) hEv
  | .call fnId args, env, st, _, _, _, _, hEv => by
    simp only [evalExpr] at hEv
    cases h1 : evalIntExprList fnEnv taskDone env st args with | error _ => simp [h1, bind, Except.bind] at hEv | ok p1 =>
    simp only [h1, bind, Except.bind] at hEv
    cases hf : fnEnv fnId p1.1 with
    | none => simp [hf] at hEv
    | some v => simp only [hf, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact False.elim
  | .intrinsic fn args, env, st, _, rv, hP, hNo, hEv => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    cases fn with
    | abs =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
      simp only [evalExpr] at hEv
      cases h1 : evalExpr fnEnv taskDone env st e with | error _ => simp [h1, bind, Except.bind] at hEv | ok p =>
      simp only [h1, bind, Except.bind] at hEv; rcases p with ⟨v1, _⟩
      cases v1 with
      | int n => simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact False.elim
      | _ => simp at hEv
    | andThen =>
      simp only [evalExpr] at hEv
      obtain ⟨n, hn⟩ := evalShortCircuit_returns_int fnEnv taskDone args true env st rv _ hEv
      subst hn; exact False.elim
    | orElse =>
      simp only [evalExpr] at hEv
      obtain ⟨n, hn⟩ := evalShortCircuit_returns_int fnEnv taskDone args false env st rv _ hEv
      subst hn; exact False.elim
    | bufferAt =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e0 =>
      cases e0 with
      | var sym =>
        simp only [evalExpr] at hEv
        cases hL : env.lookupBuf sym with
        | none => simp [hL] at hEv
        | some b0 =>
          simp only [hL] at hEv
          cases hO : evalOptIntExprList fnEnv taskDone env st r with
          | error _ => simp [hO, bind, Except.bind] at hEv
          | ok p =>
            simp only [hO, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEv
            rcases hEv with ⟨rfl, _⟩
            unfold Env.lookupBuf at hL
            cases hv : env sym with
            | none => simp [hv] at hL
            | some rv0 =>
              rw [hv, Option.bind_some] at hL
              cases rv0 with
              | buf b1 =>
                simp only [RuntimeVal.asBuf?, Option.some.injEq] at hL; subst b1
                have hNoB := hNo sym (.buf b0) hv (by simp [exprMentionsVar, exprMentionsVarOptList])
                simp only [ValHasAllocId] at hNoB
                unfold BufferVal.bufferAt
                split
                · exact False.elim
                · dsimp only; split
                  · exact False.elim
                  · exact hNoB
              | _ => simp [RuntimeVal.asBuf?] at hL
      | _ => simp [evalExpr] at hEv
    | bufferSizeBytes | validateBuffer =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e0 =>
      cases e0 with
      | var sym =>
        cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
        simp only [evalExpr] at hEv; split at hEv <;>
          (simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact False.elim)
      | _ => simp [evalExpr] at hEv
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [isPureIntrinsic] at hP

theorem evalLetExprBindings_noAllocId (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) (targetId : AllocId) :
    ∀ (lets : List (Var × Expr)) (env : Env) (st : RuntimeState) (env' : Env) (st' : RuntimeState),
      isPureExprLets lets = true →
      (∀ v rv0, env v = some rv0 → exprMentionsVarLets v lets = true → ¬ ValHasAllocId targetId rv0) →
      evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st') →
      ∀ v rv, env' v = some rv →
        (¬ ValHasAllocId targetId rv) ∨ (lets.any (fun p => p.1 == v) = false ∧ env v = some rv)
  | [], env, _, env', _, _, _, hEv, v, rv, hv => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩
    exact Or.inr ⟨rfl, hv⟩
  | (w, e) :: rest, env, st, env', st', hP, hNo, hEv, v, rv, hv => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP
    simp only [evalLetExprBindings] at hEv
    cases h1 : evalExpr fnEnv taskDone env st e with
    | error _ => simp [h1, bind, Except.bind] at hEv
    | ok p1 =>
      simp only [h1, bind, Except.bind] at hEv
      have hNoE : ¬ ValHasAllocId targetId p1.1 :=
        evalExpr_noAllocId fnEnv taskDone targetId e env st p1.2 p1.1 hP.1
          (fun u rvu hu hm => hNo u rvu hu (by simp [exprMentionsVarLets, hm])) h1
      have hNoRest : ∀ u rvu, (env.set w p1.1) u = some rvu → exprMentionsVarLets u rest = true →
          ¬ ValHasAllocId targetId rvu := by
        intro u rvu hu hm
        by_cases huw : u = w
        · subst huw; rw [Env.set_same, Option.some.injEq] at hu; subst rvu; exact hNoE
        · rw [Env.set_ne _ _ huw] at hu
          apply hNo u rvu hu
          simp [exprMentionsVarLets, hm]
      rcases evalLetExprBindings_noAllocId fnEnv taskDone targetId rest (env.set w p1.1) p1.2 env' st' hP.2 hNoRest hEv v rv hv with hN | ⟨hNotR, hOld⟩
      · exact Or.inl hN
      · by_cases hvw : v = w
        · subst hvw; rw [Env.set_same, Option.some.injEq] at hOld; subst rv; exact Or.inl hNoE
        · rw [Env.set_ne _ _ hvw] at hOld
          exact Or.inr ⟨by simp [beq_false_of_ne (Ne.symm hvw), hNotR], hOld⟩

end

theorem evalExpr_unmasked_of_not_mentions {mask : AllocId → Coord → Prop} {tracked : List Var}
    (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) {e : Expr} {env : Env} {st st' : RuntimeState}
    {rv : RuntimeVal}
    (hP : isPureExpr e = true)
    (hTr : ∀ v rv0, env v = some rv0 → v ∉ tracked → ∀ id, ValHasAllocId id rv0 → ∀ k, mask id k)
    (hNot : exprMentionsAnyVar tracked e = false)
    (hEv : evalExpr fnEnv taskDone env st e = .ok (rv, st')) :
    ∀ id, ValHasAllocId id rv → ∀ k, mask id k := by
  intro id hHas k
  by_contra hNotM
  have hNo : ∀ v rv0, env v = some rv0 → exprMentionsVar v e = true → ¬ ValHasAllocId id rv0 := by
    intro v rv0 hv hm hId
    have hvNotTr : v ∉ tracked := by
      intro hmem
      unfold exprMentionsAnyVar at hNot
      rw [List.any_eq_false] at hNot
      exact absurd hm (by simp [hNot v hmem])
    exact hNotM (hTr v rv0 hv hvNotTr id hId k)
  exact evalExpr_noAllocId fnEnv taskDone id e env st st' rv hP hNo hEv hHas

theorem evalLetExprBindings_unmasked_of_not_mentions {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {lets : List (Var × Expr)} {env env' : Env} {st st' : RuntimeState}
    (hP : isPureExprLets lets = true)
    (hTr : ∀ v rv0, env v = some rv0 → v ∉ tracked → ∀ id, ValHasAllocId id rv0 → ∀ k, mask id k)
    (hNot : exprLetsMentionsAny tracked lets = false)
    (hEv : evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st')) :
    ∀ v rv, env' v = some rv →
      (v ∉ tracked ∨ lets.any (fun p => p.1 == v) = true) →
      ∀ id, ValHasAllocId id rv → ∀ k, mask id k := by
  intro v rv hv hCond id hHas k
  by_contra hNotM
  have hNo : ∀ u rvu, env u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId id rvu := by
    intro u rvu hu hm hId
    have huNotTr : u ∉ tracked := by
      intro hmem
      unfold exprLetsMentionsAny at hNot
      rw [List.any_eq_false] at hNot
      exact absurd hm (by simp [hNot u hmem])
    exact hNotM (hTr u rvu hu huNotTr id hId k)
  rcases evalLetExprBindings_noAllocId fnEnv taskDone id lets env st env' st' hP hNo hEv v rv hv with hN | ⟨hNotB, hOld⟩
  · exact hN hHas
  · rcases hCond with hvNotTr | hBound
    · exact hNotM (hTr v rv hOld hvNotTr id hHas k)
    · rw [hNotB] at hBound; cases hBound

theorem envRel_set_buf_tracked {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (sym : Var) {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (hM : BufMaskOk mask hOpt bOpt) (hR : BufCoordMapInRange bOpt)
    (hL : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) :
    EnvRel n₀ φ mask (sym :: tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) where
  val_rel := fun v => by
    by_cases hv : v = sym
    · subst hv; simp [Env.set_same, ValRel, hB]
    · rw [Env.set_ne _ _ hv, Env.set_ne _ _ hv]; exact hE.val_rel v
  mask_ok := fun v b hEq => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq, RuntimeVal.buf.injEq] at hEq; subst b; exact hM
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.mask_ok v b hEq
  tracked_ok := fun v rv hEq hNot => by
    have hvNe : v ≠ sym := fun h => hNot (h ▸ List.mem_cons_self)
    have hvNotTr : v ∉ tracked := fun hm => hNot (List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hm, by simp [hvNe]⟩))
    rw [Env.set_ne _ _ hvNe] at hEq
    exact hE.tracked_ok v rv hEq hvNotTr
  range_ok := envCoordMapInRange_set_buf hE.range_ok sym hR
  init_live := fun v rv id a hEq hHas hLt hG => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; exact hL id a hHas hLt hG
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.init_live v rv id a hEq hHas hLt hG

theorem envRel_set_buf_unmasked {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (sym : Var) {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (hU : ∀ id, bOpt.backing = .alloc id → ∀ k, mask id k)
    (hR : BufCoordMapInRange bOpt)
    (hL : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) where
  val_rel := fun v => by
    by_cases hv : v = sym
    · subst hv; simp [Env.set_same, ValRel, hB]
    · rw [Env.set_ne _ _ hv, Env.set_ne _ _ hv]; exact hE.val_rel v
  mask_ok := fun v b hEq => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq, RuntimeVal.buf.injEq] at hEq; subst b
      exact bufMaskOk_of_unmasked hU
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.mask_ok v b hEq
  tracked_ok := fun v rv hEq hNot id hId k => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv
      exact hU id hId k
    · rw [Env.set_ne _ _ hv] at hEq
      have hvNotTr : v ∉ tracked := fun hm => hNot (List.mem_filter.mpr ⟨hm, by simp [hv]⟩)
      exact hE.tracked_ok v rv hEq hvNotTr id hId k
  range_ok := envCoordMapInRange_set_buf hE.range_ok sym hR
  init_live := fun v rv id a hEq hHas hLt hG => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; exact hL id a hHas hLt hG
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.init_live v rv id a hEq hHas hLt hG

theorem envRel_set_int {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) (sym : Var) (n : Int) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) hOpt
      (envOpt.set sym (.int n)) (envOrig.set sym (.int n)) where
  val_rel := fun v => by
    by_cases hv : v = sym
    · subst hv; simp [Env.set_same, ValRel]
    · rw [Env.set_ne _ _ hv, Env.set_ne _ _ hv]; exact hE.val_rel v
  mask_ok := fun v b hEq => by
    by_cases hv : v = sym
    · subst hv; simp [Env.set_same] at hEq
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.mask_ok v b hEq
  tracked_ok := fun v rv hEq hNot id hId k => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; cases hId
    · rw [Env.set_ne _ _ hv] at hEq
      have hvNotTr : v ∉ tracked := fun hm => hNot (List.mem_filter.mpr ⟨hm, by simp [hv]⟩)
      exact hE.tracked_ok v rv hEq hvNotTr id hId k
  range_ok := envCoordMapInRange_set_nonBuf hE.range_ok sym (by intro b h; cases h)
  init_live := fun v rv id a hEq hHas hLt hG => by
    by_cases hv : v = sym
    · subst hv; rw [Env.set_same, Option.some.injEq] at hEq; subst rv; cases hHas
    · rw [Env.set_ne _ _ hv] at hEq; exact hE.init_live v rv id a hEq hHas hLt hG

theorem execCopyStmt_rel {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    {srcOpt srcOrig dstOpt dstOrig : BufferVal} {srcX : List Expr} {dstX : List Var}
    {padOpt? padOrig? : Option BufferVal}
    (hP : isPureExprList srcX = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hSrc : BufRel φ srcOpt srcOrig) (hSrcM : BufMaskOk mask stOpt.heap srcOpt)
    (hDst : BufRel φ dstOpt dstOrig)
    (hPad : match padOpt?, padOrig? with
      | none, none => True
      | some p1, some p2 => BufRel φ p1 p2 ∧ BufMaskOk mask stOpt.heap p1
      | _, _ => False) :
    match execCopyStmt fnEnv taskDone envOpt stOpt srcOpt srcX dstOpt dstX padOpt?,
          execCopyStmt fnEnv taskDone envOrig stOrig srcOrig srcX dstOrig dstX padOrig? with
    | .ok s1, .ok s2 =>
      StateRel n₀ φ mask s1 s2 ∧
      HeapMetaPreserved stOpt.heap s1.heap ∧
      HeapMetaPreserved stOrig.heap s2.heap
    | .error e1, .error e2 => e1 = e2
    | _, _ => False := by
  unfold execCopyStmt
  rw [bufRel_isEmpty hDst, bufRel_isNull hDst]
  by_cases hSkip : (dstOrig.isEmpty || dstOrig.isNull) = true
  · simp only [hSkip, ↓reduceIte, pure, Except.pure]
    exact ⟨hSt, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
    have hDom : dstOpt.domain = dstOrig.domain := by simp [BufferVal.domain, hDst.2.1]
    rw [hDom]
    let stepOpt : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c => do
      let envC := bindOutputCoords envOpt dstX c
      let (cSrc, st₁) ← evalIntExprList fnEnv taskDone envC curSt srcX
      if !srcOpt.isNull && srcOpt.containsCoord cSrc then
        match st₁.heap.readBuf srcOpt cSrc with
        | some v => match st₁.heap.writeBuf dstOpt c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else
        match padOpt? with
        | some padBuf =>
          if !padBuf.isNull && padBuf.containsCoord c then
            match st₁.heap.readBuf padBuf c with
            | some v => match st₁.heap.writeBuf dstOpt c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
    let stepOrig : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c => do
      let envC := bindOutputCoords envOrig dstX c
      let (cSrc, st₁) ← evalIntExprList fnEnv taskDone envC curSt srcX
      if !srcOrig.isNull && srcOrig.containsCoord cSrc then
        match st₁.heap.readBuf srcOrig cSrc with
        | some v => match st₁.heap.writeBuf dstOrig c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else
        match padOrig? with
        | some padBuf =>
          if !padBuf.isNull && padBuf.containsCoord c then
            match st₁.heap.readBuf padBuf c with
            | some v => match st₁.heap.writeBuf dstOrig c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
    have hOneStep : ∀ (c : Coord) (sOpt sOrig : RuntimeState),
        StateRel n₀ φ mask sOpt sOrig →
        HeapMetaPreserved stOpt.heap sOpt.heap →
        HeapMetaPreserved stOrig.heap sOrig.heap →
        match stepOpt sOpt c, stepOrig sOrig c with
        | .ok r1, .ok r2 =>
          StateRel n₀ φ mask r1 r2 ∧
          HeapMetaPreserved stOpt.heap r1.heap ∧
          HeapMetaPreserved stOrig.heap r2.heap
        | .error e1, .error e2 => e1 = e2
        | _, _ => False := by
      intro c sOpt sOrig hS hM1 hM2
      dsimp only [stepOpt, stepOrig, bind, Except.bind]
      have hVBind : ∀ (vs : List Var) (cs0 : List Int) (e1 e2 : Env),
          (∀ v, match e1 v, e2 v with | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False) →
          ∀ v, match bindOutputCoords e1 vs cs0 v, bindOutputCoords e2 vs cs0 v with
            | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False := by
        intro vs cs0
        unfold bindOutputCoords
        suffices ∀ (xs : List (Var × Nat)) (e1 e2 : Env),
            (∀ v, match e1 v, e2 v with | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False) →
            ∀ v, match xs.foldl (fun e (w, i) => e.set w (.int (cs0.getD i 0))) e1 v,
                       xs.foldl (fun e (w, i) => e.set w (.int (cs0.getD i 0))) e2 v with
              | none, none => True | some r1, some r2 => ValRel φ r1 r2 | _, _ => False from
          this (vs.zipIdx)
        intro xs; induction xs with
        | nil => intro e1 e2 hv; exact hv
        | cons hd tl iht =>
          intro e1 e2 hv
          rcases hd with ⟨w, i⟩
          simp only [List.foldl_cons]
          apply iht
          intro v; by_cases hvw : v = w
          · subst hvw; simp [Env.set_same, ValRel]
          · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hv v
      have hEv := evalIntExprList_rel fnEnv taskDone srcX
        (bindOutputCoords envOpt dstX c) (bindOutputCoords envOrig dstX c) sOpt sOrig hP
        (hVBind dstX c envOpt envOrig hE.val_rel)
      cases h1 : evalIntExprList fnEnv taskDone (bindOutputCoords envOpt dstX c) sOpt srcX with
      | error e1 =>
        cases h2 : evalIntExprList fnEnv taskDone (bindOutputCoords envOrig dstX c) sOrig srcX with
        | error e2 => simp only [h1, h2] at hEv; exact hEv
        | ok _ => simp [h1, h2] at hEv
      | ok p1 =>
        cases h2 : evalIntExprList fnEnv taskDone (bindOutputCoords envOrig dstX c) sOrig srcX with
        | error _ => simp [h1, h2] at hEv
        | ok p2 =>
          rcases p1 with ⟨c1, s1⟩; rcases p2 with ⟨c2, s2⟩
          simp only [h1, h2] at hEv; rcases hEv with ⟨hEqC, hS1, hS2⟩
          subst c1; subst s1; subst s2
          dsimp only
          rw [bufRel_isNull hSrc, bufRel_containsCoord hSrc]
          by_cases hInSrc : (!srcOrig.isNull && srcOrig.containsCoord c2) = true
          · simp only [hInSrc, ↓reduceIte]
            have hSrcM' := bufMaskOk_of_heapMetaPreserved hSt.1.mask_fresh hM1 hSrcM
            rw [bufRel_readBuf hS.1 hSrc hSrcM' c2]
            cases hR : sOrig.heap.readBuf srcOrig c2 with
            | none => rfl
            | some v =>
              dsimp only
              have hW := bufRel_writeBuf hS.1 hDst c v
              cases hw1 : sOpt.heap.writeBuf dstOpt c v with
              | none =>
                cases hw2 : sOrig.heap.writeBuf dstOrig c v with
                | none => rfl
                | some _ => simp [hw1, hw2] at hW
              | some hOpt' =>
                cases hw2 : sOrig.heap.writeBuf dstOrig c v with
                | none => simp [hw1, hw2] at hW
                | some hOrig' =>
                  simp only [hw1, hw2] at hW; rcases hW with ⟨hH', _, _, _⟩
                  exact ⟨⟨hH', hS.2.1, hS.2.2.1, hS.2.2.2⟩,
                    heapMetaPreserved_trans hM1 (heapMetaPreserved_writeBuf hw1),
                    heapMetaPreserved_trans hM2 (heapMetaPreserved_writeBuf hw2)⟩
          · simp only [hInSrc, Bool.false_eq_true, ↓reduceIte]
            cases padOpt? with
            | none =>
              cases padOrig? with
              | none => exact ⟨hS, hM1, hM2⟩
              | some _ => cases hPad
            | some pb1 =>
              cases padOrig? with
              | none => cases hPad
              | some pb2 =>
                dsimp only
                rcases hPad with ⟨hPB, hPM⟩
                rw [bufRel_isNull hPB, bufRel_containsCoord hPB]
                by_cases hInPad : (!pb2.isNull && pb2.containsCoord c) = true
                · simp only [hInPad, ↓reduceIte]
                  have hPM' := bufMaskOk_of_heapMetaPreserved hSt.1.mask_fresh hM1 hPM
                  rw [bufRel_readBuf hS.1 hPB hPM' c]
                  cases hR : sOrig.heap.readBuf pb2 c with
                  | none => rfl
                  | some v =>
                    dsimp only
                    have hW := bufRel_writeBuf hS.1 hDst c v
                    cases hw1 : sOpt.heap.writeBuf dstOpt c v with
                    | none =>
                      cases hw2 : sOrig.heap.writeBuf dstOrig c v with
                      | none => rfl
                      | some _ => simp [hw1, hw2] at hW
                    | some hOpt' =>
                      cases hw2 : sOrig.heap.writeBuf dstOrig c v with
                      | none => simp [hw1, hw2] at hW
                      | some hOrig' =>
                        simp only [hw1, hw2] at hW; rcases hW with ⟨hH', _, _, _⟩
                        exact ⟨⟨hH', hS.2.1, hS.2.2.1, hS.2.2.2⟩,
                          heapMetaPreserved_trans hM1 (heapMetaPreserved_writeBuf hw1),
                          heapMetaPreserved_trans hM2 (heapMetaPreserved_writeBuf hw2)⟩
                · simp only [hInPad, Bool.false_eq_true, ↓reduceIte]
    have hStep : ∀ (cs : List Coord) (sOpt sOrig : RuntimeState),
        StateRel n₀ φ mask sOpt sOrig →
        HeapMetaPreserved stOpt.heap sOpt.heap →
        HeapMetaPreserved stOrig.heap sOrig.heap →
        match cs.foldlM stepOpt sOpt, cs.foldlM stepOrig sOrig with
        | .ok r1, .ok r2 =>
          StateRel n₀ φ mask r1 r2 ∧
          HeapMetaPreserved stOpt.heap r1.heap ∧
          HeapMetaPreserved stOrig.heap r2.heap
        | .error e1, .error e2 => e1 = e2
        | _, _ => False := by
      intro cs; induction cs with
      | nil =>
        intro sOpt sOrig hS hM1 hM2
        simp only [List.foldlM_nil, pure, Except.pure]; exact ⟨hS, hM1, hM2⟩
      | cons c rest ih =>
        intro sOpt sOrig hS hM1 hM2
        simp only [List.foldlM_cons, bind, Except.bind]
        have h1 := hOneStep c sOpt sOrig hS hM1 hM2
        cases hs1 : stepOpt sOpt c with
        | error e1 =>
          cases hs2 : stepOrig sOrig c with
          | error e2 => simp only [hs1, hs2] at h1; exact h1
          | ok _ => simp [hs1, hs2] at h1
        | ok r1 =>
          cases hs2 : stepOrig sOrig c with
          | error _ => simp [hs1, hs2] at h1
          | ok r2 =>
            simp only [hs1, hs2] at h1
            exact ih r1 r2 h1.1 h1.2.1 h1.2.2
    exact hStep (Box.allCoords dstOrig.domain) stOpt stOrig hSt
      (heapMetaPreserved_refl _) (heapMetaPreserved_refl _)

theorem heapRel_alloc_sync {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {hOpt hOrig : Heap} (hH : HeapRel n₀ φ mask hOpt hOrig)
    (dims : List DimVal) (es : Int) (storage : MemoryType) :
    let rOpt := hOpt.alloc dims es storage
    let rOrig := hOrig.alloc dims es storage
    let φ' : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    HeapRel n₀ φ' mask rOpt.2.2 rOrig.2.2 ∧
    PhiExt hOpt hOrig φ φ' ∧
    HeapMetaPreserved hOpt rOpt.2.2 ∧
    HeapMetaPreserved hOrig rOrig.2.2 ∧
    BufRel φ' rOpt.2.1 rOrig.2.1 ∧
    (∀ k, mask rOpt.1 k) := by
  dsimp only
  set id1 : AllocId := ⟨hOpt.allocs.length⟩
  set id2 : AllocId := ⟨hOrig.allocs.length⟩
  set h1' : Heap := ⟨hOpt.allocs ++ [Alloc.empty dims es storage]⟩
  set h2' : Heap := ⟨hOrig.allocs ++ [Alloc.empty dims es storage]⟩
  set φ' : AllocId → Option AllocId := fun id => if id == id1 then some id2 else φ id
  have hId1Ne : ∀ id : AllocId, id.id < hOpt.allocs.length → id ≠ id1 :=
    fun id hid heq => by rw [heq] at hid; exact Nat.lt_irrefl _ hid
  have hId2Ne : ∀ id : AllocId, id.id < hOrig.allocs.length → id ≠ id2 :=
    fun id hid heq => by rw [heq] at hid; exact Nat.lt_irrefl _ hid
  have hH' : HeapRel n₀ φ' mask h1' h2' :=
    { n0_le_opt := by simp [h1']; have := hH.n0_le_opt; omega
      n0_le_orig := by simp [h2']; have := hH.n0_le_orig; omega
      init_fixed := fun id hid => by
        obtain ⟨hφ, hM, hG⟩ := hH.init_fixed id hid
        have hLt1 : id.id < hOpt.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_opt
        have hLt2 : id.id < hOrig.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_orig
        refine ⟨?_, hM, ?_⟩
        · simp only [φ', beq_false_of_ne (hId1Ne id hLt1), Bool.false_eq_true, ↓reduceIte, hφ]
        · unfold Heap.get? at hG ⊢
          simp [h1', h2', List.getElem?_append_left hLt1, List.getElem?_append_left hLt2, hG]
      dom_lt := fun i1 i2 hφ => by
        simp only [φ'] at hφ
        by_cases hEq : i1 = id1
        · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst hφ
          simp [h1', h2', id1, id2]
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hφ
          obtain ⟨h1, h2⟩ := hH.dom_lt i1 i2 hφ
          simp [h1', h2']; omega
      inj := fun i1 j1 i2 h1 h2 => by
        simp only [φ'] at h1 h2
        by_cases he1 : i1 = id1 <;> by_cases he2 : j1 = id1
        · rw [he1, he2]
        · subst he1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1
          simp only [beq_false_of_ne he2, Bool.false_eq_true, ↓reduceIte] at h2
          exact absurd h1.symm (hId2Ne i2 (hH.dom_lt j1 i2 h2).2)
        · subst he2; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2
          simp only [beq_false_of_ne he1, Bool.false_eq_true, ↓reduceIte] at h1
          exact absurd h2.symm (hId2Ne i2 (hH.dom_lt i1 i2 h1).2)
        · simp only [beq_false_of_ne he1, beq_false_of_ne he2, Bool.false_eq_true, ↓reduceIte] at h1 h2
          exact hH.inj i1 j1 i2 h1 h2
      mask_fresh := fun id hid k => hH.mask_fresh id (by simp [h1'] at hid; omega) k
      alloc_rel := fun i1 i2 a1 a2 hφ hg1 hg2 => by
        simp only [φ'] at hφ
        by_cases hEq : i1 = id1
        · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst i2
          have ha1 : a1 = Alloc.empty dims es storage := by
            unfold Heap.get? at hg1; simp [h1', id1] at hg1; exact hg1.symm
          have ha2 : a2 = Alloc.empty dims es storage := by
            unfold Heap.get? at hg2; simp [h2', id2] at hg2; exact hg2.symm
          subst ha1; subst ha2; exact ⟨allocCompat_refl _, fun _ _ _ => rfl⟩
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hφ
          obtain ⟨hLt1, hLt2⟩ := hH.dom_lt i1 i2 hφ
          unfold Heap.get? at hg1 hg2
          rw [show h1'.allocs[i1.id]? = hOpt.allocs[i1.id]? from List.getElem?_append_left hLt1] at hg1
          rw [show h2'.allocs[i2.id]? = hOrig.allocs[i2.id]? from List.getElem?_append_left hLt2] at hg2
          exact hH.alloc_rel i1 i2 a1 a2 hφ hg1 hg2 }
  have hExt : PhiExt hOpt hOrig φ φ' := by
    refine ⟨fun i1 i2 hφ => ?_, fun i1 i2 hφ => ?_⟩
    · simp only [φ', beq_false_of_ne (hId1Ne i1 (hH.dom_lt i1 i2 hφ).1), Bool.false_eq_true, ↓reduceIte, hφ]
    · simp only [φ'] at hφ
      by_cases hEq : i1 = id1
      · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst hφ
        exact Or.inr ⟨Nat.le_refl _, Nat.le_refl _⟩
      · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hφ; exact Or.inl hφ
  have hMeta1 : HeapMetaPreserved hOpt h1' := by
    intro id a ha
    have hLt : id.id < hOpt.allocs.length := (List.getElem?_eq_some_iff.mp ha).1
    exact ⟨a, by unfold Heap.get?; simp [h1', List.getElem?_append_left hLt]; exact ha, rfl, rfl, rfl, rfl⟩
  have hMeta2 : HeapMetaPreserved hOrig h2' := by
    intro id a ha
    have hLt : id.id < hOrig.allocs.length := (List.getElem?_eq_some_iff.mp ha).1
    exact ⟨a, by unfold Heap.get?; simp [h2', List.getElem?_append_left hLt]; exact ha, rfl, rfl, rfl, rfl⟩
  have hBuf : BufRel φ' (hOpt.alloc dims es storage).2.1 (hOrig.alloc dims es storage).2.1 := by
    refine ⟨rfl, rfl, rfl, ?_⟩
    simp [Heap.alloc, BackingRel, φ', id1, id2]
  exact ⟨hH', hExt, hMeta1, hMeta2, hBuf, hH.mask_fresh id1 (Nat.le_refl _)⟩

theorem heapRel_freeIfAlive_sync {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {hOpt hOrig : Heap}
    (hH : HeapRel n₀ φ mask hOpt hOrig) {idOpt idOrig : AllocId}
    (hφ : φ idOpt = some idOrig) (hGe : n₀ ≤ idOpt.id) :
    HeapRel n₀ φ mask (hOpt.freeIfAlive idOpt) (hOrig.freeIfAlive idOrig) := by
  have hFreeLen : ∀ (h : Heap) (id : AllocId), (h.freeIfAlive id).allocs.length = h.allocs.length := by
    intro h id; unfold Heap.freeIfAlive
    cases h.allocs[id.id]? with
    | none => rfl
    | some a => cases hAl : a.alive <;> simp [hAl]
  have hFreeGet : ∀ (h : Heap) (id j : AllocId),
      (h.freeIfAlive id).get? j =
        if j = id then (h.get? j).map fun a => if a.alive then { a with alive := false } else a
        else h.get? j := by
    intro h id j; unfold Heap.freeIfAlive Heap.get?
    by_cases hEq : j = id
    · subst hEq
      cases hG : h.allocs[j.id]? with
      | none => simp [hG]
      | some a =>
        have hLt : j.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hG).1
        cases hAl : a.alive <;> simp [hAl, List.getElem?_set_self hLt, hG]
    · have hNeId : id.id ≠ j.id := fun h' => hEq (by cases j; cases id; simp_all)
      simp only [hEq, ↓reduceIte]
      cases hG : h.allocs[id.id]? with
      | none => rfl
      | some a => cases hAl : a.alive <;> simp [hAl, List.getElem?_set_ne hNeId]
  have hGeOrig := heapRel_init_id_ge hH hφ hGe
  exact
    { n0_le_opt := by rw [hFreeLen]; exact hH.n0_le_opt
      n0_le_orig := by rw [hFreeLen]; exact hH.n0_le_orig
      init_fixed := fun id hid => by
        obtain ⟨h1, h2, h3⟩ := hH.init_fixed id hid
        have hNe1 : id ≠ idOpt := fun h => by rw [h] at hid; omega
        have hNe2 : id ≠ idOrig := fun h => by rw [h] at hid; omega
        refine ⟨h1, h2, ?_⟩
        rw [hFreeGet, hFreeGet]; simp [hNe1, hNe2, h3]
      dom_lt := fun i1 i2 hi => by
        rw [hFreeLen, hFreeLen]; exact hH.dom_lt i1 i2 hi
      inj := hH.inj
      mask_fresh := fun id hid k => hH.mask_fresh id (by rw [hFreeLen] at hid; exact hid) k
      alloc_rel := fun i1 i2 a1 a2 hi hg1 hg2 => by
        rw [hFreeGet] at hg1 hg2
        by_cases hEq1 : i1 = idOpt
        · subst hEq1
          have hEq2 : i2 = idOrig := Option.some.inj (hi.symm.trans hφ)
          subst hEq2
          simp only [↓reduceIte] at hg1 hg2
          cases hG1 : hOpt.get? i1 with
          | none => simp [hG1] at hg1
          | some b1 =>
            cases hG2 : hOrig.get? i2 with
            | none => simp [hG2] at hg2
            | some b2 =>
              simp only [hG1, hG2, Option.map_some, Option.some.injEq] at hg1 hg2
              obtain ⟨hComp, _⟩ := hH.alloc_rel i1 i2 b1 b2 hi hG1 hG2
              rw [hComp.2.2.1] at hg1
              cases hAl : b2.alive with
              | false =>
                simp only [hAl, Bool.false_eq_true, ↓reduceIte] at hg1 hg2
                subst a1; subst a2
                exact ⟨hComp, fun hT => by rw [hComp.2.2.1, hAl] at hT; cases hT⟩
              | true =>
                simp only [hAl, ↓reduceIte] at hg1 hg2
                subst a1; subst a2
                refine ⟨⟨hComp.1, hComp.2.1, rfl, hComp.2.2.2⟩, fun hT => by cases hT⟩
        · have hNe2 : i2 ≠ idOrig := fun h => hEq1 (hH.inj i1 idOpt idOrig (h ▸ hi) hφ)
          simp only [hEq1, hNe2, ↓reduceIte] at hg1 hg2
          exact hH.alloc_rel i1 i2 a1 a2 hi hg1 hg2 }

/-! #### Unified Callback Transport Lemmas (Normal + Target In-Place Calls) -/

/-- Unified soundness transport for `callStmt`: given a runtime callback `cb` matching `opSpec`
    succeeding on `hOpt`, produces `cbSpec opSpec` succeeding on `hOrig` and preserving `HeapRel`
    from `(φIn, maskIn)` to `(φOut, maskOut)`. -/
theorem cbSpec_step_of_rel {n₀ : Nat}
    {φIn φOut : AllocId → Option AllocId}
    {maskIn maskOut : AllocId → Coord → Prop}
    {hOpt hOpt' hOrig : Heap} {opSpec : OpSpec} {cb : RuntimeCallback}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int}
    (hH : HeapRel n₀ φIn maskIn hOpt hOrig)
    (hMatch : CallbackMatchesSpec cb opSpec)
    (hCb : cb inBufsOpt outBufsOpt scalars hOpt = .ok hOpt')
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φIn b1 b2 ∧ BufMaskOk maskIn hOpt b1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 →
      BufRel φOut b1 b2)
    (hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
      ob.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    (hInitOut : ∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k))
    (hDomOut : ∀ id1 id2, φOut id1 = some id2 →
      id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length)
    (hInjOut : ∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1)
    (hFreshOut : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, maskOut id k)
    (hCompatOut : ∀ id1 id2 a1 a2, φOut id1 = some id2 →
      hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      AllocCompat a1 a2 ∧
      (a1.alive = true → ∀ k, maskOut id1 k →
        ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) :
    ∃ hOrig' : Heap,
      cbSpec opSpec inBufsOrig outBufsOrig scalars hOrig = .ok hOrig' ∧
      HeapRel n₀ φOut maskOut hOpt' hOrig' ∧
      HeapMetaPreserved hOpt hOpt' ∧
      HeapMetaPreserved hOrig hOrig' := by
  obtain ⟨hCb1, hCb2, hCb3⟩ := hMatch inBufsOpt outBufsOpt scalars hOpt hOpt' hCb
  have hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig) := by
    apply List.ext_getElem?
    intro i
    simp only [List.getElem?_map]
    by_cases hi : i < inBufsOpt.length
    · have hi' : i < inBufsOrig.length := hInLen ▸ hi
      rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi']
      simp only [Option.map_some, Option.some.injEq]
      obtain ⟨hB, hM⟩ := hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
      exact bufRel_readMathBuf hH hB hM
    · have hi' : ¬ (i < inBufsOrig.length) := by omega
      rw [List.getElem?_eq_none (Nat.le_of_not_lt hi), List.getElem?_eq_none (Nat.le_of_not_lt hi')]; rfl
  have hOptPres : ∀ (id1 : AllocId) (a1 : Alloc), hOpt.get? id1 = some a1 →
      ∃ a1', hOpt'.get? id1 = some a1' ∧
        a1'.dims = a1.dims ∧ a1'.elemSize = a1.elemSize ∧
        a1'.storage = a1.storage ∧ a1'.alive = a1.alive ∧
        (∀ key, ¬ CellInWrittenRegion outBufsOpt id1 a1.dims key → a1'.cells key = a1.cells key) := by
    intro id1 a1 ha1
    by_cases hMem : id1 ∈ outBufsOpt.filterMap BufferVal.allocId?
    · obtain ⟨ob, hobMem, hIdEq⟩ := List.mem_filterMap.mp hMem
      have hBk : ob.backing = .alloc id1 := by
        unfold BufferVal.allocId? BufBacking.allocId? at hIdEq
        cases hb : ob.backing <;> simp [hb] at hIdEq; subst hIdEq; rfl
      exact hCb2 ob id1 a1 hobMem hBk ha1
    · exact ⟨a1, hCb3 id1 a1 hMem ha1, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
  have hMetaOpt : HeapMetaPreserved hOpt hOpt' := fun id a ha => by
    obtain ⟨a', ha', hd, he, hs, hal, _⟩ := hOptPres id a ha; exact ⟨a', ha', hd, he, hs, hal⟩
  have hLenOptLe : hOpt.allocs.length ≤ hOpt'.allocs.length := heapMetaPreserved_length_le hMetaOpt
  have hReadOptCell : ∀ (j : Nat) (obOpt : BufferVal) (id1 : AllocId) (a1' : Alloc) (c : Coord),
      outBufsOpt[j]? = some obOpt → obOpt.backing = .alloc id1 → obOpt.isEmpty = false →
      obOpt.ContainsCoord c → hOpt'.get? id1 = some a1' → a1'.alive = true →
      a1'.cells (foldCoord a1'.dims (obOpt.toAllocCoord c)) =
        opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) j c := by
    intro j obOpt id1 a1' c hj hBk hNe hC hG' hAl
    have hNull : obOpt.isNull = false := by simp [BufferVal.isNull, hBk, BufBacking.isNone]
    have hSpec := hCb1 j obOpt hj hNull hNe c hC
    rw [hInMathEq] at hSpec
    rw [← hSpec]
    unfold Heap.readBuf
    have hCont : obOpt.containsCoord c = true := by
      unfold BufferVal.containsCoord; rw [List.all_eq_true]
      intro p hp; rcases p with ⟨d, i⟩
      obtain ⟨idx, hidx, hgi⟩ := List.getElem_of_mem hp
      have hidx' : idx < obOpt.dims.length := by simpa using hidx
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
      have hiEq : i = idx := by simpa using hgi.2.symm
      subst hiEq
      have hdEq : obOpt.dims[i]? = some d := by rw [List.getElem?_eq_getElem hidx', hgi.1]
      exact (DimVal.contains_iff d _).mpr (hC i d hdEq)
    simp [hCont, hBk, hG', hAl, Alloc.read]
  let hOrig' := applySpecWrites opSpec inBufsOrig outBufsOrig scalars hOrig
  have hWrittenIff : ∀ (id1 id2 : AllocId) (a1 a2 : Alloc) (key : Coord),
      φOut id1 = some id2 → AllocCompat a1 a2 →
      (CellInWrittenRegion outBufsOpt id1 a1.dims key ↔
       ∃ (j : Nat) (ob2 : BufferVal) (c : Coord), outBufsOrig[j]? = some ob2 ∧ ob2.backing = .alloc id2 ∧
         ob2.isEmpty = false ∧ ob2.ContainsCoord c ∧
         foldCoord a2.dims (ob2.toAllocCoord c) = key) := by
    intro id1 id2 a1 a2 key hφ hComp
    constructor
    · rintro ⟨ob1, hob1Mem, hBk1, hNe1, c, hC1, hKey1⟩
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob1Mem
      have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
      have hBk2 : outBufsOrig[j].backing = .alloc id2 := by
        have hbr := hB.2.2.2; rw [hBk1] at hbr
        cases hb2 : outBufsOrig[j].backing <;> simp [hb2, BackingRel] at hbr
        rw [hφ, Option.some.injEq] at hbr; subst hbr; rfl
      refine ⟨j, outBufsOrig[j], c, List.getElem?_eq_getElem hj', hBk2,
        (bufRel_isEmpty hB).symm.trans hNe1, (bufRel_ContainsCoord_iff hB c).mp hC1, ?_⟩
      rw [← bufRel_toAllocCoord hB c, ← allocCompat_foldCoord_eq hComp]; exact hKey1
    · rintro ⟨j, ob2, c, hj2, hBk2, hNe2, hC2, hKey2⟩
      have hj' : j < outBufsOrig.length := (List.getElem?_eq_some_iff.mp hj2).1
      have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) hj2
      have hBk1 : outBufsOpt[j].backing = .alloc id1 := by
        have hbr := hB.2.2.2; rw [hBk2] at hbr
        cases hb1 : outBufsOpt[j].backing <;> simp [hb1, BackingRel] at hbr
        rename_i id1'
        have hEq := hInjOut id1' id1 id2 hbr hφ; subst hEq; rfl
      refine ⟨outBufsOpt[j], List.getElem_mem hj, hBk1,
        (bufRel_isEmpty hB).trans hNe2, c, (bufRel_ContainsCoord_iff hB c).mpr hC2, ?_⟩
      rw [bufRel_toAllocCoord hB c, allocCompat_foldCoord_eq hComp]; exact hKey2
  have hPost : CallbackPost opSpec inBufsOrig outBufsOrig scalars hOrig hOrig' := by
    refine ⟨?_, ?_, ?_⟩
    · intro j ob2 hj2 hNull2 hNe2 c hC2
      have hj' : j < outBufsOrig.length := (List.getElem?_eq_some_iff.mp hj2).1
      have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) hj2
      have hNull1 : outBufsOpt[j].isNull = false := (bufRel_isNull hB).trans hNull2
      have hNe1 : outBufsOpt[j].isEmpty = false := (bufRel_isEmpty hB).trans hNe2
      have hC1 : outBufsOpt[j].ContainsCoord c := (bufRel_ContainsCoord_iff hB c).mpr hC2
      have hSpec1 := hCb1 j _ (List.getElem?_eq_getElem hj) hNull1 hNe1 c hC1
      rw [hInMathEq] at hSpec1
      have hCont2 : ob2.containsCoord c = true := by
        unfold BufferVal.containsCoord; rw [List.all_eq_true]
        intro p hp; rcases p with ⟨d, i⟩
        obtain ⟨idx, hidx, hgi⟩ := List.getElem_of_mem hp
        have hidx' : idx < ob2.dims.length := by simpa using hidx
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
        have hiEq : i = idx := by simpa using hgi.2.symm
        subst hiEq
        exact (DimVal.contains_iff d _).mpr (hC2 i d (by rw [List.getElem?_eq_getElem hidx', hgi.1]))
      have hBack := hB.2.2.2
      cases hb2 : ob2.backing with
      | none => simp [BufferVal.isNull, hb2, BufBacking.isNone] at hNull2
      | const cb2 =>
        cases hb1 : outBufsOpt[j].backing <;> simp [hb1, hb2, BackingRel] at hBack
        subst hBack
        rw [← hSpec1]; unfold Heap.readBuf
        rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c, hCont2, hb1, hb2]
      | alloc id2 =>
        cases hb1 : outBufsOpt[j].backing <;> simp [hb1, hb2, BackingRel] at hBack
        rename_i id1
        obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hBack
        have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
        have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
        obtain ⟨hComp, _⟩ := hCompatOut id1 id2 _ _ hBack hG1 hG2
        obtain ⟨a1', ha1', hD1', _, _, hAl1', _⟩ := hOptPres id1 _ hG1
        unfold Heap.readBuf
        simp only [hCont2, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hb2]
        rw [show hOrig'.get? id2 = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id2,
          hG2, Option.map_some]
        cases hAl2 : hOrig.allocs[id2.id].alive with
        | false =>
          have hAl1 : a1'.alive = false := by rw [hAl1', hComp.2.2.1, hAl2]
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [← hSpec1]; unfold Heap.readBuf
          rw [bufRel_containsCoord hB c, hCont2]; simp [hb1, ha1', hAl1, hAl2]
        | true =>
          have hAl1 : a1'.alive = true := by rw [hAl1', hComp.2.2.1, hAl2]
          simp only [↓reduceIte, Alloc.read]
          have hEx : ∃ (j' : Nat) (ob' : BufferVal) (c' : Coord), outBufsOrig[j']? = some ob' ∧ ob'.backing = .alloc id2 ∧
              ob'.isEmpty = false ∧ ob'.ContainsCoord c' ∧
              foldCoord hOrig.allocs[id2.id].dims (ob'.toAllocCoord c') =
                foldCoord hOrig.allocs[id2.id].dims (ob2.toAllocCoord c) :=
            ⟨j, ob2, c, hj2, hb2, hNe2, hC2, rfl⟩
          simp only [hEx, ↓reduceDIte]
          have hCh := hEx.choose_spec
          have hCh2 := hCh.choose_spec
          rcases hCh2.choose_spec with ⟨hjW, hBkW, hNeW, hCW, hKeyW⟩
          have hjW' : hEx.choose < outBufsOrig.length := (List.getElem?_eq_some_iff.mp hjW).1
          have hjWOpt : hEx.choose < outBufsOpt.length := hOutLen.symm ▸ hjW'
          have hBW := hOutRel hEx.choose _ _ (List.getElem?_eq_getElem hjWOpt) hjW
          have hBkW1 : outBufsOpt[hEx.choose].backing = .alloc id1 := by
            have hbr := hBW.2.2.2; rw [hBkW] at hbr
            cases hbx : outBufsOpt[hEx.choose].backing with
            | none => rw [hbx] at hbr; cases hbr
            | const _ => rw [hbx] at hbr; cases hbr
            | alloc id1' =>
              rw [hbx] at hbr; simp only [BackingRel] at hbr
              have hEq := hInjOut id1' id1 id2 hbr hBack; subst hEq; rfl
          have hValW := hReadOptCell hEx.choose outBufsOpt[hEx.choose] id1 a1' hCh2.choose
            (List.getElem?_eq_getElem hjWOpt) hBkW1 ((bufRel_isEmpty hBW).trans hNeW)
            ((bufRel_ContainsCoord_iff hBW _).mpr hCW) ha1' hAl1
          have hValJ := hReadOptCell j outBufsOpt[j] id1 a1' c
            (List.getElem?_eq_getElem hj) hb1 hNe1 hC1 ha1' hAl1
          rw [← hValW, ← hValJ]
          congr 1
          rw [hD1', allocCompat_foldCoord_eq hComp, allocCompat_foldCoord_eq hComp,
            bufRel_toAllocCoord hBW, bufRel_toAllocCoord hB]
          exact hKeyW
    · intro ob2 id2 a2 _ _ ha2
      have hG2' : hOrig'.get? id2 = some (if a2.alive then
          { a2 with cells := fun key =>
              letI := Classical.propDecidable
              if hw : ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord,
                  outBufsOrig[j]? = some ob ∧ ob.backing = .alloc id2 ∧
                  ob.isEmpty = false ∧ ob.ContainsCoord c ∧
                  foldCoord a2.dims (ob.toAllocCoord c) = key then
                opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) hw.choose hw.choose_spec.choose_spec.choose
              else a2.cells key }
          else a2) := by
        rw [show hOrig'.get? id2 = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id2, ha2]
        rfl
      refine ⟨_, hG2', ?_, ?_, ?_, ?_, ?_⟩
      · cases a2.alive <;> rfl
      · cases a2.alive <;> rfl
      · cases a2.alive <;> rfl
      · cases hAl : a2.alive <;> simp [hAl]
      · intro key hNotW
        cases hAl : a2.alive with
        | false => rfl
        | true =>
          simp only [↓reduceIte]
          have hNotEx : ¬ ∃ (j : Nat) (ob' : BufferVal) (c : Coord), outBufsOrig[j]? = some ob' ∧ ob'.backing = .alloc id2 ∧
              ob'.isEmpty = false ∧ ob'.ContainsCoord c ∧
              foldCoord a2.dims (ob'.toAllocCoord c) = key := by
            rintro ⟨j, ob', c, hj, hBk, hNe, hC, hKey⟩
            exact hNotW ⟨ob', List.mem_of_getElem? hj, hBk, hNe, c, hC, hKey⟩
          simp only [hNotEx, ↓reduceDIte]
    · intro id2 a2 hNotMem ha2
      rw [show hOrig'.get? id2 = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id2, ha2]
      simp only [Option.map_some, Option.some.injEq]
      cases hAl : a2.alive with
      | false => rfl
      | true =>
        rcases a2 with ⟨d2, e2, s2, al2, cs2⟩
        dsimp only at hAl; subst hAl
        simp only [↓reduceIte, Alloc.mk.injEq, true_and]
        funext key
        have hNotEx : ¬ ∃ (j : Nat) (ob' : BufferVal) (c : Coord), outBufsOrig[j]? = some ob' ∧ ob'.backing = .alloc id2 ∧
            ob'.isEmpty = false ∧ ob'.ContainsCoord c ∧
            foldCoord d2 (ob'.toAllocCoord c) = key := by
          rintro ⟨j, ob', _, hj, hBk, _, _, _⟩
          apply hNotMem
          rw [List.mem_filterMap]
          exact ⟨ob', List.mem_of_getElem? hj, by simp [BufferVal.allocId?, hBk, BufBacking.allocId?]⟩
        simp only [hNotEx, ↓reduceDIte]
  have hCbSpecOk : cbSpec opSpec inBufsOrig outBufsOrig scalars hOrig = .ok hOrig' := by
    unfold cbSpec; dsimp only
    split
    · rfl
    · rename_i hNot; exact absurd hPost hNot
  have hAllocRel : ∀ id1 id2 a1' a2', φOut id1 = some id2 →
      hOpt'.get? id1 = some a1' → hOrig'.get? id2 = some a2' →
      AllocCompat a1' a2' ∧ (a1'.alive = true → ∀ k, maskOut id1 k → a1'.cells k = a2'.cells k) := by
    intro id1 id2 a1' a2' hφ hg1' hg2'
    obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hφ
    have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    obtain ⟨hComp, hCellsOld⟩ := hCompatOut id1 id2 _ _ hφ hG1 hG2
    obtain ⟨a1'', ha1'', hD1, hE1, hS1, hA1, hUntouch1⟩ := hOptPres id1 _ hG1
    have hEq1 : a1' = a1'' := Option.some.inj (hg1'.symm.trans ha1'')
    subst hEq1
    rw [show hOrig'.get? id2 = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id2,
      hG2, Option.map_some, Option.some.injEq] at hg2'
    have hComp' : AllocCompat a1' a2' := by
      cases hAl2 : hOrig.allocs[id2.id].alive with
      | false =>
        simp only [hAl2, Bool.false_eq_true, ↓reduceIte] at hg2'; subst hg2'
        exact ⟨hE1.trans hComp.1, hS1.trans hComp.2.1, hA1.trans hComp.2.2.1, by rw [hD1]; exact hComp.2.2.2⟩
      | true =>
        simp only [hAl2, ↓reduceIte] at hg2'; subst hg2'
        exact ⟨hE1.trans hComp.1, hS1.trans hComp.2.1, by dsimp only; rw [hA1, hComp.2.2.1, hAl2], by rw [hD1]; exact hComp.2.2.2⟩
    refine ⟨hComp', fun hAl1' k hk => ?_⟩
    have hAl1 : hOpt.allocs[id1.id].alive = true := hA1 ▸ hAl1'
    have hAl2 : hOrig.allocs[id2.id].alive = true := hComp.2.2.1 ▸ hAl1
    simp only [hAl2, ↓reduceIte] at hg2'
    subst a2'
    dsimp only
    by_cases hEx : ∃ (j : Nat) (ob2 : BufferVal) (c : Coord), outBufsOrig[j]? = some ob2 ∧ ob2.backing = .alloc id2 ∧
        ob2.isEmpty = false ∧ ob2.ContainsCoord c ∧
        foldCoord hOrig.allocs[id2.id].dims (ob2.toAllocCoord c) = k
    · simp only [hEx, ↓reduceDIte]
      have hCh := hEx.choose_spec; have hCh2 := hCh.choose_spec
      rcases hCh2.choose_spec with ⟨hjW, hBkW, hNeW, hCW, hKeyW⟩
      have hjW' : hEx.choose < outBufsOrig.length := (List.getElem?_eq_some_iff.mp hjW).1
      have hjWOpt : hEx.choose < outBufsOpt.length := hOutLen.symm ▸ hjW'
      have hBW := hOutRel hEx.choose _ _ (List.getElem?_eq_getElem hjWOpt) hjW
      have hBkW1 : outBufsOpt[hEx.choose].backing = .alloc id1 := by
        have hbr := hBW.2.2.2; rw [hBkW] at hbr
        cases hbx : outBufsOpt[hEx.choose].backing with
        | none => rw [hbx] at hbr; cases hbr
        | const _ => rw [hbx] at hbr; cases hbr
        | alloc id1' =>
          rw [hbx] at hbr; simp only [BackingRel] at hbr
          have hEq := hInjOut id1' id1 id2 hbr hφ; subst hEq; rfl
      have hValW := hReadOptCell hEx.choose outBufsOpt[hEx.choose] id1 a1' hCh2.choose
        (List.getElem?_eq_getElem hjWOpt) hBkW1 ((bufRel_isEmpty hBW).trans hNeW)
        ((bufRel_ContainsCoord_iff hBW _).mpr hCW) ha1'' hAl1'
      have hFoldEq : foldCoord a1'.dims (outBufsOpt[hEx.choose].toAllocCoord hCh2.choose) = k := by
        rw [hD1, allocCompat_foldCoord_eq hComp, bufRel_toAllocCoord hBW]; exact hKeyW
      calc a1'.cells k = a1'.cells (foldCoord a1'.dims (outBufsOpt[hEx.choose].toAllocCoord hCh2.choose)) := by rw [hFoldEq]
        _ = opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) hEx.choose hCh2.choose := hValW
    · simp only [hEx, ↓reduceDIte]
      have hNotW1 : ¬ CellInWrittenRegion outBufsOpt id1 hOpt.allocs[id1.id].dims k :=
        fun hw => hEx ((hWrittenIff id1 id2 _ _ k hφ hComp).mp hw)
      rw [hUntouch1 k hNotW1]
      exact hCellsOld hAl1 k hk hNotW1
  have hH' : HeapRel n₀ φOut maskOut hOpt' hOrig' :=
    { n0_le_opt := Nat.le_trans hH.n0_le_opt hLenOptLe
      n0_le_orig := by rw [applySpecWrites_length]; exact hH.n0_le_orig
      init_fixed := fun id hid => by
        obtain ⟨hφId, hMaskId⟩ := hInitOut id hid
        obtain ⟨_, _, hOldEq⟩ := hH.init_fixed id hid
        refine ⟨hφId, hMaskId, ?_⟩
        have hLt1 : id.id < hOpt.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_opt
        have hLt2 : id.id < hOrig.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_orig
        have hG1 : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLt1
        have hG2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hLt2
        have hAInit : hOpt.allocs[id.id] = hOrig.allocs[id.id] := Option.some.inj (hG1.symm.trans (hOldEq.trans hG2))
        obtain ⟨a1', ha1', hD1, hE1, hS1, hA1, _⟩ := hOptPres id _ hG1
        have hG2' : ∃ a2', hOrig'.get? id = some a2' ∧ a2'.dims = hOrig.allocs[id.id].dims ∧
            a2'.elemSize = hOrig.allocs[id.id].elemSize ∧ a2'.storage = hOrig.allocs[id.id].storage ∧
            a2'.alive = hOrig.allocs[id.id].alive := by
          rw [show hOrig'.get? id = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id, hG2]
          cases hAl0 : hOrig.allocs[id.id].alive <;> simp only [hAl0, Option.map_some, Bool.false_eq_true, ↓reduceIte] <;>
            exact ⟨_, rfl, rfl, rfl, rfl, by simp [hAl0]⟩
        rcases hG2' with ⟨a2', ha2', hD2, hE2, hS2, hA2⟩
        rw [ha1', ha2', Option.some.injEq]
        obtain ⟨_, hCells⟩ := hAllocRel id id a1' a2' hφId ha1' ha2'
        have hDimsEq : a1'.dims = a2'.dims := by rw [hD1, hD2, hAInit]
        have hEsEq : a1'.elemSize = a2'.elemSize := by rw [hE1, hE2, hAInit]
        have hStEq : a1'.storage = a2'.storage := by rw [hS1, hS2, hAInit]
        have hAlEq : a1'.alive = a2'.alive := by rw [hA1, hA2, hAInit]
        have hCellsEq : a1'.cells = a2'.cells := by
          cases hAl : a1'.alive with
          | true => funext k; exact hCells hAl k (hMaskId k)
          | false =>
            have hAlOld : hOpt.allocs[id.id].alive = false := by rw [← hA1, hAl]
            have hNotMem : id ∉ outBufsOpt.filterMap BufferVal.allocId? := by
              intro hMem
              obtain ⟨ob, hobMem, hIdEq⟩ := List.mem_filterMap.mp hMem
              have hBk : ob.backing = .alloc id := by
                unfold BufferVal.allocId? BufBacking.allocId? at hIdEq
                cases hb : ob.backing <;> simp [hb] at hIdEq; subst hIdEq; rfl
              have := hOutInitLive ob hobMem id _ hBk hid hG1
              rw [hAlOld] at this; cases this
            have hUnchOpt := hCb3 id _ hNotMem hG1
            have hEq1 : a1' = hOpt.allocs[id.id] := Option.some.inj (ha1'.symm.trans hUnchOpt)
            have hAlOrig : hOrig.allocs[id.id].alive = false := by rw [← hAInit, hAlOld]
            rw [show hOrig'.get? id = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id,
              hG2, Option.map_some, Option.some.injEq] at ha2'
            simp only [hAlOrig, Bool.false_eq_true, ↓reduceIte] at ha2'
            rw [hEq1, ← ha2', hAInit]
        cases a1'; cases a2'; simp_all
      dom_lt := fun i1 i2 hφ => by
        obtain ⟨h1, h2⟩ := hDomOut i1 i2 hφ
        rw [applySpecWrites_length]; exact ⟨Nat.lt_of_lt_of_le h1 hLenOptLe, h2⟩
      inj := hInjOut
      mask_fresh := fun id hid k => hFreshOut id (Nat.le_trans hLenOptLe hid) k
      alloc_rel := hAllocRel }
  have hMetaOrig : HeapMetaPreserved hOrig hOrig' := fun id a ha => by
    rw [show hOrig'.get? id = _ from applySpecWrites_get? opSpec inBufsOrig outBufsOrig scalars hOrig id, ha]
    cases hAl0 : a.alive <;> simp only [hAl0, Option.map_some, Bool.false_eq_true, ↓reduceIte] <;>
      exact ⟨_, rfl, rfl, rfl, rfl, by simp [hAl0]⟩
  exact ⟨hOrig', hCbSpecOk, hH', hMetaOpt, hMetaOrig⟩

/-- Unified completeness transport for `callStmt`: given `ValidCallArgs` and `opSpec` definedness
    on `hOrig`, proves `ValidCallArgs` on `hOpt`, invokes `CallbackTotalOnValid`, and transports
    `HeapRel` across both callbacks. -/
theorem cb_valid_step_of_rel {n₀ : Nat}
    {φIn φOut : AllocId → Option AllocId}
    {maskIn maskOut : AllocId → Coord → Prop}
    {hOpt hOrig hOrig' : Heap} {f : Func} {attrs : CallAttrs}
    {opSpec : OpSpec} {cb : RuntimeCallback}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int}
    (hH : HeapRel n₀ φIn maskIn hOpt hOrig)
    (hMatch : CallbackMatchesSpec cb opSpec)
    (hTotal : CallbackTotalOnValid f attrs cb opSpec)
    (hCbOrig : cb inBufsOrig outBufsOrig scalars hOrig = .ok hOrig')
    (hValOrig : ValidCallArgs f attrs inBufsOrig outBufsOrig hOrig)
    (hDefOrig : ∀ (j : Nat) (ob : BufferVal),
      outBufsOrig[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c →
        (opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) j c).isSome)
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φIn b1 b2 ∧ BufMaskOk maskIn hOpt b1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 →
      BufRel φOut b1 b2)
    (hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
      inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob →
      ib.isEmpty = false → ob.isEmpty = false →
      ib.backing = .alloc id → ob.backing = .alloc id →
      attrs.allowsInPlace j i f.inputs.length = true)
    (hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
      ob.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    (hInitOut : ∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k))
    (hDomOut : ∀ id1 id2, φOut id1 = some id2 →
      id1.id < hOpt.allocs.length ∧ id2.id < hOrig.allocs.length)
    (hInjOut : ∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1)
    (hFreshOut : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, maskOut id k)
    (hCompatOut : ∀ id1 id2 a1 a2, φOut id1 = some id2 →
      hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      AllocCompat a1 a2 ∧
      (a1.alive = true → ∀ k, maskOut id1 k →
        ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) :
    ∃ hOpt' : Heap,
      cb inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' ∧
      ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt ∧
      (∀ (j : Nat) (ob : BufferVal),
        outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
        ∀ c : Coord, ob.ContainsCoord c →
          (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome) ∧
      HeapRel n₀ φOut maskOut hOpt' hOrig' ∧
      HeapMetaPreserved hOpt hOpt' ∧
      HeapMetaPreserved hOrig hOrig' := by
  have hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig) := by
    apply List.ext_getElem?
    intro i; simp only [List.getElem?_map]
    by_cases hi : i < inBufsOpt.length
    · have hi' : i < inBufsOrig.length := hInLen ▸ hi
      rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi']
      simp only [Option.map_some, Option.some.injEq]
      obtain ⟨hB, hM⟩ := hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
      exact bufRel_readMathBuf hH hB hM
    · have hi' : ¬ (i < inBufsOrig.length) := by omega
      rw [List.getElem?_eq_none (Nat.le_of_not_lt hi), List.getElem?_eq_none (Nat.le_of_not_lt hi')]; rfl
  have hValOpt : ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt := by
    rcases hValOrig with ⟨hIL, hOL, hInL, hOutL, hNSA, hOutDisj, _⟩
    refine ⟨hInLen.trans hIL, hOutLen.trans hOL, ?_, ?_, ?_, ?_, hInPlaceOk⟩
    · intro b hb id1 hBk1
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hb
      have hi' : i < inBufsOrig.length := hInLen ▸ hi
      obtain ⟨hB, _⟩ := hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
      have hbr := hB.2.2.2; rw [hBk1] at hbr
      cases hb2 : inBufsOrig[i].backing <;> simp [hb2, BackingRel] at hbr
      rename_i id2
      have hLive2 := hInL _ (List.getElem_mem hi') id2 hb2
      obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hbr
      have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
      have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
      obtain ⟨hComp, _⟩ := hH.alloc_rel id1 id2 _ _ hbr hG1 hG2
      unfold Heap.isLive at hLive2 ⊢; rw [hG1]; rw [hG2] at hLive2; dsimp only at hLive2 ⊢; rw [hComp.2.2.1]; exact hLive2
    · intro b hb id1 hBk1
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb
      have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
      have hbr := hB.2.2.2; rw [hBk1] at hbr
      cases hb2 : outBufsOrig[j].backing <;> simp [hb2, BackingRel] at hbr
      rename_i id2
      have hLive2 := hOutL _ (List.getElem_mem hj') id2 hb2
      obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hbr
      have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
      have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
      obtain ⟨hComp, _⟩ := hCompatOut id1 id2 _ _ hbr hG1 hG2
      unfold Heap.isLive at hLive2 ⊢; rw [hG1]; rw [hG2] at hLive2; dsimp only at hLive2 ⊢; rw [hComp.2.2.1]; exact hLive2
    · intro b hb
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb
      have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
      have hN := hNSA _ (List.getElem_mem hj')
      unfold NonSelfAliased at hN ⊢; rw [hB.2.1]; exact hN
    · intro j1 j2 o1 o2 id1 hne hj1 hj2 hNe1 hNe2 hBk1 hBk2
      have hlt1 : j1 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
      have hlt2 : j2 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj2).1
      have hB1 := hOutRel j1 _ _ hj1 (List.getElem?_eq_getElem hlt1)
      have hB2 := hOutRel j2 _ _ hj2 (List.getElem?_eq_getElem hlt2)
      have hbr1 := hB1.2.2.2; rw [hBk1] at hbr1
      have hbr2 := hB2.2.2.2; rw [hBk2] at hbr2
      cases hb1' : outBufsOrig[j1].backing <;> simp [hb1', BackingRel] at hbr1
      cases hb2' : outBufsOrig[j2].backing <;> simp [hb2', BackingRel] at hbr2
      rename_i id2a id2b
      have hIdEq : id2a = id2b := Option.some.inj (hbr1.symm.trans hbr2)
      subst hIdEq
      exact hOutDisj j1 j2 _ _ id2a hne (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
        ((bufRel_isEmpty hB1).symm.trans hNe1) ((bufRel_isEmpty hB2).symm.trans hNe2) hb1' hb2'
  have hDefOpt : ∀ (j : Nat) (ob : BufferVal),
      outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c →
        (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome := by
    intro j ob1 hj1 hNull1 hNe1 c hC1
    rw [hInMathEq]
    have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
    have hB := hOutRel j _ _ hj1 (List.getElem?_eq_getElem hj')
    exact hDefOrig j _ (List.getElem?_eq_getElem hj') ((bufRel_isNull hB).symm.trans hNull1)
      ((bufRel_isEmpty hB).symm.trans hNe1) c ((bufRel_ContainsCoord_iff hB c).mp hC1)
  obtain ⟨hOpt', hCbOpt⟩ := hTotal inBufsOpt outBufsOpt scalars hOpt hValOpt hDefOpt
  obtain ⟨hOpt1, hOpt2, hOpt3⟩ := hMatch inBufsOpt outBufsOpt scalars hOpt hOpt' hCbOpt
  obtain ⟨hOrig1, hOrig2, hOrig3⟩ := hMatch inBufsOrig outBufsOrig scalars hOrig hOrig' hCbOrig
  have hPres : ∀ (outBs : List BufferVal) (h h' : Heap),
      (∀ ob id a, ob ∈ outBs → ob.backing = .alloc id → h.get? id = some a →
        ∃ a', h'.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
          a'.storage = a.storage ∧ a'.alive = a.alive ∧
          ∀ key, ¬ CellInWrittenRegion outBs id a.dims key → a'.cells key = a.cells key) →
      Heap.SameOutside (outBs.filterMap BufferVal.allocId?) h h' →
      ∀ id a, h.get? id = some a →
        ∃ a', h'.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
          a'.storage = a.storage ∧ a'.alive = a.alive ∧
          ∀ key, ¬ CellInWrittenRegion outBs id a.dims key → a'.cells key = a.cells key := by
    intro outBs h h' h2 h3 id a ha
    by_cases hMem : id ∈ outBs.filterMap BufferVal.allocId?
    · obtain ⟨ob, hobMem, hIdEq⟩ := List.mem_filterMap.mp hMem
      have hBk : ob.backing = .alloc id := by
        unfold BufferVal.allocId? BufBacking.allocId? at hIdEq
        cases hb : ob.backing <;> simp [hb] at hIdEq; subst hIdEq; rfl
      exact h2 ob id a hobMem hBk ha
    · exact ⟨a, h3 id a hMem ha, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
  have hOptPres := hPres outBufsOpt hOpt hOpt' hOpt2 hOpt3
  have hOrigPres := hPres outBufsOrig hOrig hOrig' hOrig2 hOrig3
  have hMetaOpt : HeapMetaPreserved hOpt hOpt' := fun id a ha => by
    obtain ⟨a', ha', hd, he, hs, hal, _⟩ := hOptPres id a ha; exact ⟨a', ha', hd, he, hs, hal⟩
  have hMetaOrig : HeapMetaPreserved hOrig hOrig' := fun id a ha => by
    obtain ⟨a', ha', hd, he, hs, hal, _⟩ := hOrigPres id a ha; exact ⟨a', ha', hd, he, hs, hal⟩
  have hLenOptLe := heapMetaPreserved_length_le hMetaOpt
  have hLenOrigLe := heapMetaPreserved_length_le hMetaOrig
  have hReadCell : ∀ (outBs : List BufferVal) (inMath : List MathBuf) (h' : Heap),
      (∀ (j : Nat) (ob : BufferVal), outBs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
        ∀ c : Coord, ob.ContainsCoord c → h'.readBuf ob c = opSpec scalars inMath j c) →
      ∀ (j : Nat) (ob : BufferVal) (id : AllocId) (a' : Alloc) (c : Coord),
        outBs[j]? = some ob → ob.backing = .alloc id → ob.isEmpty = false → ob.ContainsCoord c →
        h'.get? id = some a' → a'.alive = true →
        a'.cells (foldCoord a'.dims (ob.toAllocCoord c)) = opSpec scalars inMath j c := by
    intro outBs inMath h' h1 j ob id a' c hj hBk hNe hC hG' hAl
    have hNull : ob.isNull = false := by simp [BufferVal.isNull, hBk, BufBacking.isNone]
    rw [← h1 j ob hj hNull hNe c hC]
    unfold Heap.readBuf
    have hCont : ob.containsCoord c = true := by
      unfold BufferVal.containsCoord; rw [List.all_eq_true]
      intro p hp; rcases p with ⟨d, i⟩
      obtain ⟨idx, hidx, hgi⟩ := List.getElem_of_mem hp
      have hidx' : idx < ob.dims.length := by simpa using hidx
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
      have hiEq : i = idx := by simpa using hgi.2.symm
      subst hiEq
      exact (DimVal.contains_iff d _).mpr (hC i d (by rw [List.getElem?_eq_getElem hidx', hgi.1]))
    simp [hCont, hBk, hG', hAl, Alloc.read]
  have hAllocRel : ∀ id1 id2 a1' a2', φOut id1 = some id2 →
      hOpt'.get? id1 = some a1' → hOrig'.get? id2 = some a2' →
      AllocCompat a1' a2' ∧ (a1'.alive = true → ∀ k, maskOut id1 k → a1'.cells k = a2'.cells k) := by
    intro id1 id2 a1' a2' hφ hg1' hg2'
    obtain ⟨hLt1, hLt2⟩ := hDomOut id1 id2 hφ
    have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    obtain ⟨hComp, hCellsOld⟩ := hCompatOut id1 id2 _ _ hφ hG1 hG2
    obtain ⟨a1'', ha1'', hD1, hE1, hS1, hA1, hU1⟩ := hOptPres id1 _ hG1
    obtain ⟨a2'', ha2'', hD2, hE2, hS2, hA2, hU2⟩ := hOrigPres id2 _ hG2
    have hEq1 : a1' = a1'' := Option.some.inj (hg1'.symm.trans ha1'')
    have hEq2 : a2' = a2'' := Option.some.inj (hg2'.symm.trans ha2'')
    subst hEq1; subst hEq2
    refine ⟨⟨by rw [hE1, hE2, hComp.1], by rw [hS1, hS2, hComp.2.1],
      by rw [hA1, hA2, hComp.2.2.1], by rw [hD1, hD2]; exact hComp.2.2.2⟩, fun hAl1' k hk => ?_⟩
    have hAl1 : hOpt.allocs[id1.id].alive = true := hA1 ▸ hAl1'
    have hAl2 : hOrig.allocs[id2.id].alive = true := hComp.2.2.1 ▸ hAl1
    have hAl2' : a2'.alive = true := hA2.trans hAl2
    by_cases hW1 : CellInWrittenRegion outBufsOpt id1 hOpt.allocs[id1.id].dims k
    · rcases hW1 with ⟨ob1, hob1Mem, hBk1, hNe1, c, hC1, hKey1⟩
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob1Mem
      have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
      have hBk2 : outBufsOrig[j].backing = .alloc id2 := by
        have hbr := hB.2.2.2; rw [hBk1] at hbr
        cases hb2 : outBufsOrig[j].backing <;> simp [hb2, BackingRel] at hbr
        rw [hφ, Option.some.injEq] at hbr; subst hbr; rfl
      have hV1 := hReadCell outBufsOpt (inBufsOpt.map (readMathBuf hOpt)) hOpt' hOpt1
        j outBufsOpt[j] id1 a1' c (List.getElem?_eq_getElem hj) hBk1 hNe1 hC1 ha1'' hAl1'
      have hV2 := hReadCell outBufsOrig (inBufsOrig.map (readMathBuf hOrig)) hOrig' hOrig1
        j outBufsOrig[j] id2 a2' c (List.getElem?_eq_getElem hj') hBk2
        ((bufRel_isEmpty hB).symm.trans hNe1) ((bufRel_ContainsCoord_iff hB c).mp hC1) ha2'' hAl2'
      have hK1 : foldCoord a1'.dims (outBufsOpt[j].toAllocCoord c) = k := by rw [hD1]; exact hKey1
      have hK2 : foldCoord a2'.dims (outBufsOrig[j].toAllocCoord c) = k := by
        rw [hD2, ← bufRel_toAllocCoord hB c, ← allocCompat_foldCoord_eq hComp]; exact hKey1
      calc a1'.cells k = a1'.cells (foldCoord a1'.dims (outBufsOpt[j].toAllocCoord c)) := by rw [hK1]
        _ = opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c := hV1
        _ = opSpec scalars (inBufsOrig.map (readMathBuf hOrig)) j c := by rw [hInMathEq]
        _ = a2'.cells (foldCoord a2'.dims (outBufsOrig[j].toAllocCoord c)) := hV2.symm
        _ = a2'.cells k := by rw [hK2]
    · have hW2 : ¬ CellInWrittenRegion outBufsOrig id2 hOrig.allocs[id2.id].dims k := by
        rintro ⟨ob2, hob2Mem, hBk2, hNe2, c, hC2, hKey2⟩
        obtain ⟨j, hj', rfl⟩ := List.getElem_of_mem hob2Mem
        have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
        have hB := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
        have hBk1 : outBufsOpt[j].backing = .alloc id1 := by
          have hbr := hB.2.2.2; rw [hBk2] at hbr
          cases hb1 : outBufsOpt[j].backing <;> simp [hb1, BackingRel] at hbr
          rename_i id1'
          have hEq := hInjOut id1' id1 id2 hbr hφ; subst hEq; rfl
        apply hW1
        refine ⟨outBufsOpt[j], List.getElem_mem hj, hBk1, (bufRel_isEmpty hB).trans hNe2,
          c, (bufRel_ContainsCoord_iff hB c).mpr hC2, ?_⟩
        rw [bufRel_toAllocCoord hB c, allocCompat_foldCoord_eq hComp]; exact hKey2
      rw [hU1 k hW1, hU2 k hW2]
      exact hCellsOld hAl1 k hk hW1
  have hH' : HeapRel n₀ φOut maskOut hOpt' hOrig' :=
    { n0_le_opt := Nat.le_trans hH.n0_le_opt hLenOptLe
      n0_le_orig := Nat.le_trans hH.n0_le_orig hLenOrigLe
      init_fixed := fun id hid => by
        obtain ⟨hφId, hMaskId⟩ := hInitOut id hid
        obtain ⟨_, _, hOldEq⟩ := hH.init_fixed id hid
        refine ⟨hφId, hMaskId, ?_⟩
        have hLt1 : id.id < hOpt.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_opt
        have hLt2 : id.id < hOrig.allocs.length := Nat.lt_of_lt_of_le hid hH.n0_le_orig
        have hG1 : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLt1
        have hG2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hLt2
        have hAInit : hOpt.allocs[id.id] = hOrig.allocs[id.id] := Option.some.inj (hG1.symm.trans (hOldEq.trans hG2))
        obtain ⟨a1', ha1', hD1, hE1, hS1, hA1, _⟩ := hOptPres id _ hG1
        obtain ⟨a2', ha2', hD2, hE2, hS2, hA2, _⟩ := hOrigPres id _ hG2
        rw [ha1', ha2', Option.some.injEq]
        obtain ⟨_, hCells⟩ := hAllocRel id id a1' a2' hφId ha1' ha2'
        have hDimsEq : a1'.dims = a2'.dims := by rw [hD1, hD2, hAInit]
        have hEsEq : a1'.elemSize = a2'.elemSize := by rw [hE1, hE2, hAInit]
        have hStEq : a1'.storage = a2'.storage := by rw [hS1, hS2, hAInit]
        have hAlEq : a1'.alive = a2'.alive := by rw [hA1, hA2, hAInit]
        have hCellsEq : a1'.cells = a2'.cells := by
          cases hAl : a1'.alive with
          | true => funext k; exact hCells hAl k (hMaskId k)
          | false =>
            have hAlOld : hOpt.allocs[id.id].alive = false := by rw [← hA1, hAl]
            have hAlOrig : hOrig.allocs[id.id].alive = false := by rw [← hAInit, hAlOld]
            have hNotMem1 : id ∉ outBufsOpt.filterMap BufferVal.allocId? := by
              intro hMem
              obtain ⟨ob, hobMem, hIdEq⟩ := List.mem_filterMap.mp hMem
              have hBk : ob.backing = .alloc id := by
                unfold BufferVal.allocId? BufBacking.allocId? at hIdEq
                cases hb : ob.backing <;> simp [hb] at hIdEq; subst hIdEq; rfl
              have := hOutInitLive ob hobMem id _ hBk hid hG1
              rw [hAlOld] at this; cases this
            have hNotMem2 : id ∉ outBufsOrig.filterMap BufferVal.allocId? := by
              intro hMem
              obtain ⟨ob, hobMem, hIdEq⟩ := List.mem_filterMap.mp hMem
              have hBk : ob.backing = .alloc id := by
                unfold BufferVal.allocId? BufBacking.allocId? at hIdEq
                cases hb : ob.backing <;> simp [hb] at hIdEq; subst hIdEq; rfl
              have hLv := hValOrig.2.2.2.1 ob hobMem id hBk
              unfold Heap.isLive at hLv; rw [hG2] at hLv; dsimp only at hLv; rw [hAlOrig] at hLv; cases hLv
            have hUnch1 := hOpt3 id _ hNotMem1 hG1
            have hUnch2 := hOrig3 id _ hNotMem2 hG2
            have hEq1 : a1' = hOpt.allocs[id.id] := Option.some.inj (ha1'.symm.trans hUnch1)
            have hEq2 : a2' = hOrig.allocs[id.id] := Option.some.inj (ha2'.symm.trans hUnch2)
            rw [hEq1, hEq2, hAInit]
        cases a1'; cases a2'; simp_all
      dom_lt := fun i1 i2 hφ => by
        obtain ⟨h1, h2⟩ := hDomOut i1 i2 hφ
        exact ⟨Nat.lt_of_lt_of_le h1 hLenOptLe, Nat.lt_of_lt_of_le h2 hLenOrigLe⟩
      inj := hInjOut
      mask_fresh := fun id hid k => hFreshOut id (Nat.le_trans hLenOptLe hid) k
      alloc_rel := hAllocRel }
  exact ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hMetaOpt, hMetaOrig⟩

/-! #### Lockstep `EvalStmt` Soundness & `EvalStmtValid` Completeness -/

theorem envRel_applyLetEnv {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var}
    {fnEnv : PureExprEnv} {taskDone : TaskId → Bool}
    {lets : List (Var × Expr)} {envOpt envOrig envOpt₁ envOrig₁ : Env}
    {stOpt stOrig stOpt₁ stOrig₁ : RuntimeState} (isCl : Bool)
    (hP : isPureExprLets lets = true)
    (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEvOpt : evalLetExprBindings fnEnv taskDone envOpt stOpt lets = .ok (envOpt₁, stOpt₁))
    (hEvOrig : evalLetExprBindings fnEnv taskDone envOrig stOrig lets = .ok (envOrig₁, stOrig₁)) :
    EnvRel n₀ φ mask
      (if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)))
      stOpt.heap (applyLetEnv lets envOpt₁ isCl) (applyLetEnv lets envOrig₁ isCl) := by
  have hRel := evalLetExprBindings_rel fnEnv taskDone lets envOpt envOrig stOpt stOrig hP hE.val_rel
  rw [hEvOpt, hEvOrig] at hRel
  rcases hRel with ⟨hVal₁, _, _⟩
  have hRange₁ := evalLetExprBindings_preserves_envCoordMapInRange fnEnv taskDone lets envOpt stOpt envOpt₁ stOpt₁ hE.range_ok hEvOpt
  have hUnm := evalLetExprBindings_unmasked_of_not_mentions fnEnv taskDone hP hE.tracked_ok hNotMent hEvOpt
  have hLive₁ : ∀ v rv id a, envOpt₁ v = some rv → ValHasAllocId id rv →
      id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true := by
    intro v rv id a hv hHas hLt hG
    by_contra hDead
    have hDeadF : a.alive = false := Bool.eq_false_iff.mpr hDead
    have hNoOld : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId id rvu := by
      intro u rvu hu _ hId
      have := hE.init_live u rvu id a hu hId hLt hG
      rw [hDeadF] at this; cases this
    rcases evalLetExprBindings_noAllocId fnEnv taskDone id lets envOpt stOpt envOpt₁ stOpt₁ hP hNoOld hEvOpt v rv hv with hN | ⟨_, hOld⟩
    · exact hN hHas
    · have := hE.init_live v rv id a hOld hHas hLt hG; rw [hDeadF] at this; cases this
  have hMask₁ : ∀ v b, envOpt₁ v = some (.buf b) → BufMaskOk mask stOpt.heap b := by
    intro v b hv
    by_cases hBound : lets.any (fun p => p.1 == v) = true
    · exact bufMaskOk_of_unmasked (fun id hBk k => hUnm v (.buf b) hv (Or.inr hBound) id hBk k)
    · have hNotB : lets.any (fun p => p.1 == v) = false := Bool.eq_false_iff.mpr hBound
      -- Since `v` is not bound in `lets`, `envOpt₁ v = envOpt v`!
      have hSame : ∀ (ls : List (Var × Expr)) (e e' : Env) (s s' : RuntimeState),
          ls.any (fun p => p.1 == v) = false →
          evalLetExprBindings fnEnv taskDone e s ls = .ok (e', s') →
          e' v = e v := by
        intro ls; induction ls with
        | nil => intro e e' s s' _ h; simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [h.1]
        | cons hd tl ih =>
          intro e e' s s' hNB h
          rcases hd with ⟨w, ex⟩
          simp only [List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNB
          simp only [evalLetExprBindings] at h
          cases hx : evalExpr fnEnv taskDone e s ex with
          | error _ => simp [hx, bind, Except.bind] at h
          | ok p =>
            simp only [hx, bind, Except.bind] at h
            rw [ih _ _ _ _ hNB.2 h, Env.set_ne _ _ (Ne.symm hNB.1)]
      rw [hSame lets envOpt envOpt₁ stOpt stOpt₁ hNotB hEvOpt] at hv
      exact hE.mask_ok v b hv
  cases isCl with
  | false =>
    simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
    refine ⟨hVal₁, hMask₁, ?_, hRange₁, hLive₁⟩
    intro v rv hv hNotTr id hId k
    have hCond : v ∉ tracked ∨ lets.any (fun p => p.1 == v) = true := by
      by_cases hMem : v ∈ tracked
      · right
        by_contra hF
        have hFf : lets.any (fun p => p.1 == v) = false := Bool.eq_false_iff.mpr hF
        exact hNotTr (List.mem_filter.mpr ⟨hMem, by simp [hFf]⟩)
      · exact Or.inl hMem
    exact hUnm v rv hv hCond id hId k
  | true =>
    simp only [applyLetEnv, ↓reduceIte]
    refine ⟨?_, ?_, ?_, envCoordMapInRange_restrict hRange₁ _, ?_⟩
    · intro v; unfold Env.restrict
      by_cases hm : v ∈ lets.map Prod.fst
      · simp only [hm, ↓reduceIte]; exact hVal₁ v
      · simp only [hm, ↓reduceIte]
    · intro v b hv; unfold Env.restrict at hv
      split at hv
      · exact hMask₁ v b hv
      · cases hv
    · intro v rv hv _ id hId k; unfold Env.restrict at hv
      split at hv
      · rename_i hMem
        have hBound : lets.any (fun p => p.1 == v) = true := by
          rw [List.any_eq_true]
          rw [List.mem_map] at hMem
          rcases hMem with ⟨p, hp, rfl⟩
          exact ⟨p, hp, beq_self_eq_true _⟩
        exact hUnm v rv hv (Or.inr hBound) id hId k
      · cases hv
    · intro v rv id a hv hHas hLt hG; unfold Env.restrict at hv
      split at hv
      · exact hLive₁ v rv id a hv hHas hLt hG
      · cases hv

theorem envRel_set_view_buf {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap}
    {envOpt envOrig : Env} {src sym : Var} {srcOpt srcOrig bOpt bOrig : BufferVal}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (hLOpt : envOpt.lookupBuf src = some srcOpt)
    (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig)
    (hBkSub : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hMask : BufMaskOk mask hOpt srcOpt → BufMaskOk mask hOpt bOpt)
    (hRange : BufCoordMapInRange srcOpt → BufCoordMapInRange bOpt) :
    EnvRel n₀ φ mask
      (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
      hOpt (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) := by
  have hLR := envRel_lookupBuf hE src
  rw [hLOpt, hLOrig] at hLR
  rcases hLR with ⟨_, hM, hR, hIL⟩
  have hIL' : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true :=
    fun id a hBk hLt hG => hIL id a (hBkSub id hBk) hLt hG
  by_cases hTr : varIn tracked src = true
  · simp only [hTr, ↓reduceIte]
    exact envRel_set_buf_tracked hE sym hRel (hMask hM) (hRange hR) hIL'
  · have hTrF : varIn tracked src = false := Bool.eq_false_iff.mpr hTr
    simp only [hTrF, Bool.false_eq_true, ↓reduceIte]
    have hSrcEq : envOpt src = some (.buf srcOpt) := by
      unfold Env.lookupBuf at hLOpt
      cases hv : envOpt src with
      | none => simp [hv] at hLOpt
      | some rv =>
        rw [hv, Option.bind_some] at hLOpt
        cases rv <;> simp [RuntimeVal.asBuf?] at hLOpt
        subst hLOpt; rfl
    exact envRel_set_buf_unmasked hE sym hRel
      (fun id hBk k => hE.tracked_ok src (.buf srcOpt) hSrcEq (varIn_eq_false.mp hTrF) id (hBkSub id hBk) k)
      (hRange hR) hIL'

def OptPadLookup (env : Env) : Option Var → Option BufferVal → Prop
  | none, pb? => pb? = none
  | some pv, pb? => ∃ pb, env.lookupBuf pv = some pb ∧ pb? = some pb

def OptPadRel (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (hOpt : Heap) : Option BufferVal → Option BufferVal → Prop
  | none, none => True
  | some p1, some p2 => BufRel φ p1 p2 ∧ BufMaskOk mask hOpt p1
  | _, _ => False

def OptBaseEval (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st st' : RuntimeState) : Option Expr → Option RuntimeVal → Prop
  | none, v? => v? = none ∧ st' = st
  | some be, v? => ∃ bv, evalExpr fnEnv taskDone env st be = .ok (bv, st') ∧ v? = some bv

def OptValRel (φ : AllocId → Option AllocId) : Option RuntimeVal → Option RuntimeVal → Prop
  | none, none => True
  | some v1, some v2 => ValRel φ v1 v2
  | _, _ => False

theorem padPair_sound {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (pad? : Option Var) (padOpt? : Option BufferVal)
    (hPadOpt : OptPadLookup envOpt pad? padOpt?) :
    ∃ padOrig?,
      OptPadLookup envOrig pad? padOrig? ∧
      OptPadRel φ mask hOpt padOpt? padOrig? := by
  cases pad? with
  | none =>
    simp only [OptPadLookup] at hPadOpt
    subst hPadOpt; exact ⟨none, rfl, trivial⟩
  | some pv =>
    simp only [OptPadLookup] at hPadOpt
    rcases hPadOpt with ⟨pb1, hPb1, rfl⟩
    have hPR := envRel_lookupBuf hE pv; rw [hPb1] at hPR
    cases hPb2 : envOrig.lookupBuf pv with
    | none => rw [hPb2] at hPR; cases hPR
    | some pb2 =>
      rw [hPb2] at hPR
      exact ⟨some pb2, ⟨pb2, hPb2, rfl⟩, ⟨hPR.1, hPR.2.1⟩⟩

theorem padPair_complete {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (pad? : Option Var) (padOrig? : Option BufferVal)
    (hPadOrig : OptPadLookup envOrig pad? padOrig?) :
    ∃ padOpt?,
      OptPadLookup envOpt pad? padOpt? ∧
      OptPadRel φ mask hOpt padOpt? padOrig? := by
  cases pad? with
  | none =>
    simp only [OptPadLookup] at hPadOrig
    subst hPadOrig; exact ⟨none, rfl, trivial⟩
  | some pv =>
    simp only [OptPadLookup] at hPadOrig
    rcases hPadOrig with ⟨pb2, hPb2, rfl⟩
    have hPR := envRel_lookupBuf hE pv; rw [hPb2] at hPR
    cases hPb1 : envOpt.lookupBuf pv with
    | none => rw [hPb1] at hPR; cases hPR
    | some pb1 =>
      rw [hPb1] at hPR
      exact ⟨some pb1, ⟨pb1, hPb1, rfl⟩, ⟨hPR.1, hPR.2.1⟩⟩

theorem basePair_sound {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {envOpt envOrig : Env} {stOpt stOrig st2Opt : RuntimeState}
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (baseE? : Option Expr) (baseOpt? : Option RuntimeVal)
    (hPure : isPureOptExpr baseE? = true)
    (hNotMent : optExprMentionsAny tracked baseE? = false)
    (hBaseOpt : OptBaseEval fnEnv taskDone envOpt stOpt st2Opt baseE? baseOpt?) :
    ∃ baseOrig?,
      st2Opt = stOpt ∧
      OptBaseEval fnEnv taskDone envOrig stOrig stOrig baseE? baseOrig? ∧
      OptValRel φ baseOpt? baseOrig? ∧
      (∀ (p : BufPtr), baseOpt? = some (.ptr (some p)) →
        (∀ id, p.backing = .alloc id → ∀ k, mask id k) ∧
        (∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)) := by
  cases baseE? with
  | none =>
    simp only [OptBaseEval] at hBaseOpt
    rcases hBaseOpt with ⟨rfl, rfl⟩
    exact ⟨none, rfl, ⟨rfl, rfl⟩, trivial, fun _ h => by cases h⟩
  | some be =>
    simp only [OptBaseEval] at hBaseOpt
    rcases hBaseOpt with ⟨bv1, hBv1, rfl⟩
    have hBR := evalExpr_rel fnEnv taskDone be envOpt envOrig stOpt stOrig hPure hE.val_rel
    rw [hBv1] at hBR
    cases hBv2 : evalExpr fnEnv taskDone envOrig stOrig be with
    | error _ => rw [hBv2] at hBR; cases hBR
    | ok pB2 =>
      rcases pB2 with ⟨bv2, st2Orig⟩
      rw [hBv2] at hBR; rcases hBR with ⟨hValB, hS2, hT2⟩; subst st2Orig
      have hUnm := evalExpr_unmasked_of_not_mentions fnEnv taskDone hPure hE.tracked_ok hNotMent hBv1
      refine ⟨some bv2, hS2, ⟨bv2, hBv2, rfl⟩, hValB, fun p hp => ?_⟩
      simp only [Option.some.injEq] at hp; subst bv1
      refine ⟨fun id hBk k => hUnm id hBk k, fun id a hBk hLt hG => ?_⟩
      by_contra hDead
      have hDeadF : a.alive = false := Bool.eq_false_iff.mpr hDead
      have hNo : ∀ v rv0, envOpt v = some rv0 → exprMentionsVar v be = true → ¬ ValHasAllocId id rv0 :=
        fun v rv0 hv _ hId => by have := hE.init_live v rv0 id a hv hId hLt hG; rw [hDeadF] at this; cases this
      exact evalExpr_noAllocId fnEnv taskDone id be envOpt stOpt st2Opt (.ptr (some p)) hPure hNo hBv1 hBk

theorem basePair_complete {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {envOpt envOrig : Env} {stOpt stOrig st2Orig : RuntimeState}
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (baseE? : Option Expr) (baseOrig? : Option RuntimeVal)
    (hPure : isPureOptExpr baseE? = true)
    (hNotMent : optExprMentionsAny tracked baseE? = false)
    (hBaseOrig : OptBaseEval fnEnv taskDone envOrig stOrig st2Orig baseE? baseOrig?) :
    ∃ baseOpt?,
      st2Orig = stOrig ∧
      OptBaseEval fnEnv taskDone envOpt stOpt stOpt baseE? baseOpt? ∧
      OptValRel φ baseOpt? baseOrig? ∧
      (∀ (p : BufPtr), baseOpt? = some (.ptr (some p)) →
        (∀ id, p.backing = .alloc id → ∀ k, mask id k) ∧
        (∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)) := by
  cases baseE? with
  | none =>
    simp only [OptBaseEval] at hBaseOrig
    rcases hBaseOrig with ⟨rfl, rfl⟩
    exact ⟨none, rfl, ⟨rfl, rfl⟩, trivial, fun _ h => by cases h⟩
  | some be =>
    simp only [OptBaseEval] at hBaseOrig
    rcases hBaseOrig with ⟨bv2, hBv2, rfl⟩
    have hBR := evalExpr_rel fnEnv taskDone be envOpt envOrig stOpt stOrig hPure hE.val_rel
    rw [hBv2] at hBR
    cases hBv1 : evalExpr fnEnv taskDone envOpt stOpt be with
    | error _ => rw [hBv1] at hBR; cases hBR
    | ok pB1 =>
      rcases pB1 with ⟨bv1, st2Opt⟩
      rw [hBv1] at hBR; rcases hBR with ⟨hValB, hS2, hT2⟩; subst st2Opt
      have hUnm := evalExpr_unmasked_of_not_mentions fnEnv taskDone hPure hE.tracked_ok hNotMent hBv1
      refine ⟨some bv1, hT2, ⟨bv1, hBv1, rfl⟩, hValB, fun p hp => ?_⟩
      simp only [Option.some.injEq] at hp; subst bv1
      refine ⟨fun id hBk k => hUnm id hBk k, fun id a hBk hLt hG => ?_⟩
      by_contra hDead
      have hDeadF : a.alive = false := Bool.eq_false_iff.mpr hDead
      have hNo : ∀ v rv0, envOpt v = some rv0 → exprMentionsVar v be = true → ¬ ValHasAllocId id rv0 :=
        fun v rv0 hv _ hId => by have := hE.init_live v rv0 id a hv hId hLt hG; rw [hDeadF] at this; cases this
      exact evalExpr_noAllocId fnEnv taskDone id be envOpt stOpt stOpt (.ptr (some p)) hPure hNo hBv1 hBk

theorem lockstep_sound_call {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList scalars = true)
    (hCalls : AllCallsInSpec spec (.callStmt opId inSyms outSyms scalars attrs))
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt')) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | call_ok hInOpt hOutOpt hScOpt hRtOp hCbOpt =>
    rename_i st1Opt inBufsOpt outBufsOpt scOpt cbOpt hOpt'
    rcases hCalls with ⟨f, hf, se, hKind⟩
    obtain ⟨opSpec, cb, hOpSpec, hRtOp2, hMatch, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
    have hCbEq : cb = cbOpt := Option.some.inj (hRtOp2.symm.trans hRtOp)
    subst hCbEq
    have hInR := envRel_lookupBuffers hE inSyms
    rw [hInOpt] at hInR
    cases hInOrig : lookupBuffers envOrig inSyms with
    | error _ => rw [hInOrig] at hInR; cases hInR
    | ok inBufsOrig =>
      rw [hInOrig] at hInR; rcases hInR with ⟨hInLen, hInRel⟩
      have hOutR := envRel_lookupBuffers hE outSyms
      rw [hOutOpt] at hOutR
      cases hOutOrig : lookupBuffers envOrig outSyms with
      | error _ => rw [hOutOrig] at hOutR; cases hOutR
      | ok outBufsOrig =>
        rw [hOutOrig] at hOutR; rcases hOutR with ⟨hOutLen, hOutRel⟩
        have hScR := evalIntExprList_rel rtEnv.exprFns (fun _ => true) scalars envOpt envOrig stOpt stOrig hP hE.val_rel
        rw [hScOpt] at hScR
        cases hScOrig : evalIntExprList rtEnv.exprFns (fun _ => true) envOrig stOrig scalars with
        | error _ => rw [hScOrig] at hScR; cases hScR
        | ok scPOrig =>
          rcases scPOrig with ⟨scOrig, st1Orig⟩
          rw [hScOrig] at hScR; rcases hScR with ⟨hScEq, hSt1Eq, hSt2Eq⟩
          subst st1Opt; subst st1Orig; subst scOpt
          have hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
              ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true := by
            intro ob hob id a hBk hLt hG
            obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
            have hj' : j < outBufsOrig.length := hOutLen ▸ hj
            exact (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.2.2 id a hBk hLt hG
          obtain ⟨hOrig', hCbSpec, hH', hMetaOpt, hMetaOrig⟩ :=
            cbSpec_step_of_rel hSt.1 hMatch hCbOpt hInLen
              (fun i b1 b2 h1 h2 => ⟨(hInRel i b1 b2 h1 h2).1, (hInRel i b1 b2 h1 h2).2.1⟩)
              hOutLen (fun j b1 b2 h1 h2 => (hOutRel j b1 b2 h1 h2).1)
              hOutInitLive
              (fun id hid => ⟨(hSt.1.init_fixed id hid).1, (hSt.1.init_fixed id hid).2.1⟩)
              hSt.1.dom_lt hSt.1.inj hSt.1.mask_fresh
              (fun i1 i2 a1 a2 hφ hg1 hg2 =>
                let hAR := hSt.1.alloc_rel i1 i2 a1 a2 hφ hg1 hg2
                ⟨hAR.1, fun hAl k hk _ => hAR.2 hAl k hk⟩)
          have hScOrigSpec : evalIntExprList (rtEnvSpec opEnv).exprFns (fun _ => true) envOrig stOrig scalars = .ok (scOrig, stOrig) := by
            rw [show (rtEnvSpec opEnv).exprFns = rtEnv.exprFns from hRef.exprFns_eq.symm]; exact hScOrig
          exact ⟨φ, { stOrig with heap := hOrig' },
            .call_ok hInOrig hOutOrig hScOrigSpec (by simp [rtEnvSpec, hOpSpec]) hCbSpec,
            ⟨hH', hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩, phiExt_refl _ _ _, hMetaOpt, hMetaOrig⟩

theorem lockstep_sound_copy {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {copyOp : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList srcX = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOpt')) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | copy_ok hSrcOpt hDstOpt hPadOpt hExecOpt =>
    rename_i srcOpt dstOpt padOpt?
    have hSrcR := envRel_lookupBuf hE src; rw [hSrcOpt] at hSrcR
    cases hSrcOrig : envOrig.lookupBuf src with
    | none => rw [hSrcOrig] at hSrcR; cases hSrcR
    | some srcOrig =>
      rw [hSrcOrig] at hSrcR; rcases hSrcR with ⟨hSrcB, hSrcM, _, _⟩
      have hDstR := envRel_lookupBuf hE dst; rw [hDstOpt] at hDstR
      cases hDstOrig : envOrig.lookupBuf dst with
      | none => rw [hDstOrig] at hDstR; cases hDstR
      | some dstOrig =>
        rw [hDstOrig] at hDstR; rcases hDstR with ⟨hDstB, _, _, _⟩
        obtain ⟨padOrig?, hPadOrig, hPadRel⟩ := padPair_sound hE pad? padOpt? (by cases pad? <;> exact hPadOpt)
        have hExR := execCopyStmt_rel (dstX := dstX) (padOpt? := padOpt?) (padOrig? := padOrig?)
          rtEnv.exprFns (fun _ => true) hP hSt hE hSrcB hSrcM hDstB
          (by cases padOpt? <;> cases padOrig? <;> exact hPadRel)
        rw [hExecOpt] at hExR
        cases hExecOrig : execCopyStmt rtEnv.exprFns (fun _ => true) envOrig stOrig srcOrig srcX dstOrig dstX padOrig? with
        | error _ => rw [hExecOrig] at hExR; cases hExR
        | ok stOrig' =>
          rw [hExecOrig] at hExR; rcases hExR with ⟨hSt', hMetaOpt, hMetaOrig⟩
          have hExecSpec : execCopyStmt (rtEnvSpec opEnv).exprFns (fun _ => true) envOrig stOrig srcOrig srcX dstOrig dstX padOrig? = .ok stOrig' := by
            rw [show (rtEnvSpec opEnv).exprFns = rtEnv.exprFns from hRef.exprFns_eq.symm]; exact hExecOrig
          exact ⟨φ, stOrig', .copy_ok hSrcOrig hDstOrig (by cases pad? <;> exact hPadOrig) hExecSpec, hSt',
            phiExt_refl _ _ _, hMetaOpt, hMetaOrig⟩

theorem lockstep_sound_allocate {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPEs : isPureExpr es = true) (hPDims : dims.all isPureDimExpr = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.allocate sym storage es dims body) (.ok stOpt'))
    (ihBody : ∀ {envOpt' envOrig' : Env} {stOpt₁ stOrig₁ stOpt₂ : RuntimeState}
        {φ₁ : AllocId → Option AllocId},
      StateRel n₀ φ₁ mask stOpt₁ stOrig₁ →
      EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) stOpt₁.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt₁ body (.ok stOpt₂) →
      ∃ φ' stOrig₂,
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig₁ body (.ok stOrig₂) ∧
        StateRel n₀ φ' mask stOpt₂ stOrig₂ ∧
        PhiExt stOpt₁.heap stOrig₁.heap φ₁ φ' ∧
        HeapMetaPreserved stOpt₁.heap stOpt₂.heap ∧
        HeapMetaPreserved stOrig₁.heap stOrig₂.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.allocate sym storage es dims body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
  cases hEv with
  | allocate_fail _ _ _ => cases hOutEq
  | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
    rename_i st1Opt st2Opt elemSize rawDims idOpt bufOpt hAllocOptH outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOpt =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
      subst stOpt'
      have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPEs hE.val_rel
      rw [hEsOpt] at hEsR
      cases hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig es with
      | error _ => rw [hEsOrig] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOrig, st1Orig⟩
        rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst elemSize
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
        rw [hDimsOpt] at hDR
        cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dims 1 DimVal.unfolded with
        | error _ => rw [hDOrig] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOrig, st2Orig⟩
          rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst rawDims
          have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts dimsOrig) esOrig storage
          rw [hAllocOpt] at hAS
          rcases hAS with ⟨hHAlloc, hExtAlloc, hMetaOptAlloc, hMetaOrigAlloc, hBufAlloc, hMaskAlloc⟩
          have hIdOptEq : idOpt = ⟨stOpt.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
          have hGeIdOpt : n₀ ≤ idOpt.id := by rw [hIdOptEq]; exact hSt.1.n0_le_opt
          have hBufRange : BufCoordMapInRange bufOpt := by
            have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts dimsOrig) esOrig storage
            rw [hAllocOpt] at h; exact h
          have hBkEq : bufOpt.backing = .alloc idOpt := by
            unfold Heap.alloc at hAllocOpt
            have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1
            have h1 := (Prod.mk.inj hAllocOpt).1
            rw [← h2, ← h1]
          have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMetaOptAlloc hE
          have hEBody := envRel_set_buf_unmasked hEAlloc sym hBufAlloc
            (fun id hBk k => by rw [hBkEq, BufBacking.alloc.injEq] at hBk; subst id; exact hMaskAlloc k)
            hBufRange
            (fun id _ hBk hLt _ => by rw [hBkEq, BufBacking.alloc.injEq] at hBk; subst id; omega)
          set rOrig := stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storage
          have hStAlloc : StateRel n₀ _ mask { stOpt with heap := hAllocOptH } { stOrig with heap := rOrig.2.2 } :=
            ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
          obtain ⟨φ', stBodyOrig, hBodyOrig, hStBody', hExtBody, hMetaOptBody, hMetaOrigBody⟩ :=
            ihBody hStAlloc hEBody hBodyOpt
          have hφId : φ' idOpt = some rOrig.1 := hExtBody.1 idOpt rOrig.1 (by simp)
          have hHFree := heapRel_freeIfAlive_sync hStBody'.1 hφId hGeIdOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          have hMetaOptAll : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idOpt) :=
            heapMetaPreserved_freeIfAlive_of_ge
              (heapMetaPreserved_trans hMetaOptAlloc hMetaOptBody) (by rw [hIdOptEq])
          have hMetaOrigAll : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive rOrig.1) :=
            heapMetaPreserved_freeIfAlive_of_ge
              (heapMetaPreserved_trans hMetaOrigAlloc hMetaOrigBody) (Nat.le_refl _)
          refine ⟨φ', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive rOrig.1 }, ?_,
            ⟨hHFree, hStBody'.2.1, hStBody'.2.2.1, hStBody'.2.2.2⟩,
            phiExt_trans (heapMetaPreserved_length_le hMetaOptAlloc)
              (heapMetaPreserved_length_le hMetaOrigAlloc) hExtAlloc hExtBody,
            hMetaOptAll, hMetaOrigAll⟩
          exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
            (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig)
            hEsGe hDimsOk (rfl : stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storage = (rOrig.1, rOrig.2.1, rOrig.2.2))
            hBodyOrig

theorem lockstep_sound_makeBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym : Var} {baseE? esE? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBase : isPureOptExpr baseE? = true) (hPEs : isPureOptExpr esE? = true)
    (hPDims : dims.all isPureDimExpr = true)
    (hEscBase : optExprMentionsAny tracked baseE? = false)
    (_hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.makeBuffer sym baseE? esE? dims body) (.ok stOpt'))
    (ihBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.makeBuffer sym baseE? esE? dims body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
    rename_i st1Opt st2Opt st3Opt esV baseOpt? rawDims bufOpt
    have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) 0 hPEs hE.val_rel
    rw [hEsOpt] at hEsR
    cases hEsOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esE? 0 with
    | error _ => rw [hEsOrig] at hEsR; cases hEsR
    | ok pEs =>
      rcases pEs with ⟨esOrig, st1Orig⟩
      rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
      obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
        basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hE baseE? baseOpt? hPBase hEscBase (by cases baseE? <;> exact hBaseOpt)
      subst st2Opt
      have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
      rw [hDimsOpt] at hDR
      cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dims 1 DimVal.unfolded with
      | error _ => rw [hDOrig] at hDR; cases hDR
      | ok pD =>
        rcases pD with ⟨dimsOrig, st3Orig⟩
        rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst rawDims
        have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
          esOrig dimsOrig (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
        rw [hBuildOpt] at hMR
        cases hBuildOrig : buildMakeBufferVal baseOrig? esOrig dimsOrig with
        | error _ => rw [hBuildOrig] at hMR; cases hMR
        | ok bufOrig =>
          rw [hBuildOrig] at hMR
          have hValOrig : bufOrig.validate = true := by
            unfold BufferVal.validate at hValOpt ⊢; rw [← hMR.1, ← hMR.2.1]; exact hValOpt
          have hEBody := envRel_set_buf_unmasked hE sym hMR
            (fun id hBk k => by
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · rw [hN] at hBk; cases hBk
              · exact (hBaseProps p hp).1 id (hEqB ▸ hBk) k)
            (bufCoordMapInRange_makeBuffer hBuildOpt)
            (fun id a hBk hLt hG => by
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · rw [hN] at hBk; cases hBk
              · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hMetaOpt, hMetaOrig⟩ := ihBody hEBody hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          refine ⟨φ', stOrig', .makeBuffer_ok (by rw [hFn]; exact hEsOrig) ?_ (by rw [hFn]; exact hDOrig) hBuildOrig hValOrig hBodyOrig,
            hSt', hExt, hMetaOpt, hMetaOrig⟩
          cases baseE? with
          | none => exact hBaseOrig
          | some be => rcases hBaseOrig with ⟨bv, hBv, hEq⟩; exact ⟨bv, by rw [hFn]; exact hBv, hEq⟩

theorem lockstep_sound_let {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPLets : isPureExprLets lets = true)
    (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.letStmt lets body isCl isCo maxS) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)))
        stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.letStmt lets body isCl isCo maxS) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | let_stmt hLetsOpt hBodyOpt =>
    rename_i envOpt₁ st1Opt
    have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hPLets hE.val_rel
    rw [hLetsOpt] at hLR
    cases hLetsOrig : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig stOrig lets with
    | error _ => rw [hLetsOrig] at hLR; cases hLR
    | ok pOrig =>
      rcases pOrig with ⟨envOrig₁, st1Orig⟩
      rw [hLetsOrig] at hLR; rcases hLR with ⟨_, hSt1Eq, hSt2Eq⟩
      subst st1Opt; subst st1Orig
      have hE' := envRel_applyLetEnv isCl hPLets hNotMent hE hLetsOpt hLetsOrig
      obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
      have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
      exact ⟨φ', stOrig', .let_stmt (by rw [hFn]; exact hLetsOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_loop {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPMw : isPureExpr mw = true) (hPBnd : isPureIntervalExpr bounds = true)
    (hPStep : isPureOptExpr step? = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.loop sym mw bounds step? body) (.ok stOpt'))
    (hLoop : ∀ {iters : List Int},
      EvalLoopIters rtEnv envOpt stOpt sym body iters (.ok stOpt') →
      ∃ φ' stOrig',
        EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.loop sym mw bounds step? body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | loop hMwOpt hBndOpt hStepOpt hIters hLoopOpt =>
    rename_i st1Opt st2Opt st3Opt mwV stepV ivV iters
    have hMwR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) hPMw hE.val_rel
    rw [hMwOpt] at hMwR
    cases hMwOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig mw with
    | error _ => rw [hMwOrig] at hMwR; cases hMwR
    | ok pMw =>
      rcases pMw with ⟨mwOrig, st1Orig⟩
      rw [hMwOrig] at hMwR; rcases hMwR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
      have hBndR := evalIntervalExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPBnd hE.val_rel
      rw [hBndOpt] at hBndR
      cases hBndOrig : evalIntervalExpr rtEnv.exprFns (fun _ => true) envOrig stOrig bounds with
      | error _ => rw [hBndOrig] at hBndR; cases hBndR
      | ok pBnd =>
        rcases pBnd with ⟨ivOrig, st2Orig⟩
        rw [hBndOrig] at hBndR; rcases hBndR with ⟨hIvEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst ivV
        have hStpR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 hPStep hE.val_rel
        rw [hStepOpt] at hStpR
        cases hStpOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig step? 1 with
        | error _ => rw [hStpOrig] at hStpR; cases hStpR
        | ok pStp =>
          rcases pStp with ⟨stpOrig, st3Orig⟩
          rw [hStpOrig] at hStpR; rcases hStpR with ⟨hStpEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst stepV
          obtain ⟨φ', stOrig', hLoopOrig, hSt', hExt, hM1, hM2⟩ := hLoop hLoopOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .loop (by rw [hFn]; exact hMwOrig) (by rw [hFn]; exact hBndOrig)
            (by rw [hFn]; exact hStpOrig) hIters hLoopOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_cropBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym src : Var} {bounds : BoxExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : bounds.all isPureIntervalExpr = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.cropBuffer sym src bounds body) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.cropBuffer sym src bounds body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | cropBuffer hLOpt hBndOpt hBodyOpt =>
    rename_i st1Opt srcOpt evBnds
    have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
    cases hLOrig : envOrig.lookupBuf src with
    | none => rw [hLOrig] at hLR; cases hLR
    | some srcOrig =>
      rw [hLOrig] at hLR
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPBnd hE.val_rel
      rw [hBndOpt] at hBR
      cases hBndOrig : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOrig stOrig bounds with
      | error _ => rw [hBndOrig] at hBR; cases hBR
      | ok pBnd =>
        rcases pBnd with ⟨evBndsOrig, st1Orig⟩
        rw [hBndOrig] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBnds
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBndsOrig)
          (fun _ hBk => (backing_of_cropBuffer srcOpt evBndsOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_cropBuffer hM evBndsOrig)
          (fun hR => bufCoordMapInRange_cropBuffer hR evBndsOrig)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .cropBuffer hLOrig (by rw [hFn]; exact hBndOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_cropDim {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : isPureIntervalExpr bounds = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.cropDim sym src dim bounds body) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.cropDim sym src dim bounds body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | cropDim hLOpt hIvOpt hBodyOpt =>
    rename_i st1Opt srcOpt ivOpt
    have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
    cases hLOrig : envOrig.lookupBuf src with
    | none => rw [hLOrig] at hLR; cases hLR
    | some srcOrig =>
      rw [hLOrig] at hLR
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hLR.1.2.1]
      rw [hDefEq] at hIvOpt
      have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hPBnd hE.val_rel
      rw [hIvOpt] at hIvR
      cases hIvOrig : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOrig stOrig bounds (srcOrig.dim dim).bounds with
      | error _ => rw [hIvOrig] at hIvR; cases hIvR
      | ok pIv =>
        rcases pIv with ⟨ivOrig, st1Orig⟩
        rw [hIvOrig] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivOrig.min ivOrig.max)
          (fun _ hBk => (backing_of_cropDim srcOpt dim ivOrig.min ivOrig.max).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_cropDim hM dim ivOrig.min ivOrig.max)
          (fun hR => bufCoordMapInRange_cropDim hR dim ivOrig.min ivOrig.max)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .cropDim hLOrig (by rw [hFn]; exact hIvOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_sliceBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExprOptList atCoords = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.sliceBuffer sym src atCoords body) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.sliceBuffer sym src atCoords body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | sliceBuffer hLOpt hAtOpt hBodyOpt =>
    rename_i st1Opt srcOpt valsOpt
    have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
    cases hLOrig : envOrig.lookupBuf src with
    | none => rw [hLOrig] at hLR; cases hLR
    | some srcOrig =>
      rw [hLOrig] at hLR
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hPAt hE.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOrig stOrig atCoords with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pAt =>
        rcases pAt with ⟨valsOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAtEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst valsOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceBuffer hLR.1 valsOrig)
          (fun _ hBk => (backing_of_sliceBuffer srcOpt valsOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_sliceBuffer hM hLR.2.2.1 valsOrig)
          (fun hR => bufCoordMapInRange_sliceBuffer hR valsOrig)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .sliceBuffer hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_sliceDim {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExpr atCoord = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.sliceDim sym src dim atCoord body) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.sliceDim sym src dim atCoord body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | sliceDim hLOpt hAtOpt hBodyOpt =>
    rename_i st1Opt srcOpt atValOpt
    have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
    cases hLOrig : envOrig.lookupBuf src with
    | none => rw [hLOrig] at hLR; cases hLR
    | some srcOrig =>
      rw [hLOrig] at hLR
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPAt hE.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig atCoord with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pAt =>
        rcases pAt with ⟨atValOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAtEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atValOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atValOrig)
          (fun _ hBk => (backing_of_sliceDim srcOpt dim atValOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_sliceDim hM hLR.2.2.1 dim atValOrig)
          (fun hR => bufCoordMapInRange_sliceDim hR dim atValOrig)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .sliceDim hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩

theorem lockstep_sound_transpose {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {perm : List (Option Nat)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hNotTr : varIn tracked src = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.transpose sym src perm body) (.ok stOpt'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig' stOrig body (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.transpose sym src perm body) (.ok stOrig') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | transpose hLOpt hBodyOpt =>
    rename_i srcOpt
    have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
    cases hLOrig : envOrig.lookupBuf src with
    | none => rw [hLOrig] at hLR; cases hLR
    | some srcOrig =>
      rw [hLOrig] at hLR; rcases hLR with ⟨hB, _, _, hIL⟩
      have hSrcEq : envOpt src = some (.buf srcOpt) := by
        unfold Env.lookupBuf at hLOpt; cases hv : envOpt src with | none => simp [hv] at hLOpt | some rv =>
        rw [hv, Option.bind_some] at hLOpt; cases rv <;> simp [RuntimeVal.asBuf?] at hLOpt; subst hLOpt; rfl
      have hE' := envRel_set_buf_unmasked hE sym (bufRel_transpose hB perm)
        (fun id hBk k => hE.tracked_ok src (.buf srcOpt) hSrcEq (varIn_eq_false.mp hNotTr) id hBk k)
        (bufCoordMapInRange_transpose srcOpt perm) hIL
      obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOpt
      exact ⟨φ', stOrig', .transpose hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩

/- Mutual lockstep soundness transport for pure-sequential statements (`EvalStmt rtEnv → EvalStmt (rtEnvSpec opEnv)`). -/
mutual

theorem evalStmt_lockstep_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} :
    ∀ {s : Stmt} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtIsPureSeq s = true →
      AllCallsInSpec spec s →
      stmtNoMaskEscape tracked s = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt s (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .nop, _, envOrig, stOpt, stOrig, _, φ, _, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOrig, .nop envOrig stOrig, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, _, hSt, hE, hEv =>
    lockstep_sound_call hRef hP hCalls hSt hE hEv
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, hP, _, _, hSt, hE, hEv =>
    lockstep_sound_copy hRef hP hSt hE hEv
  | .letStmt _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_let] at hCalls
    rw [stmtNoMaskEscape_let] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_sound_let hRef hP.1 hEsc.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc.2 hSt hEB hEvB)
  | .block _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_block] at hP
    rw [allCallsInSpec_block] at hCalls
    rw [stmtNoMaskEscape_block] at hEsc
    cases hEv with
    | block hBs =>
      obtain ⟨φ', stOrig', hBsOrig, hSt', hExt, hM1, hM2⟩ :=
        evalStmts_lockstep_sound_to_spec hRef hP hCalls hEsc hSt hE hBs
      exact ⟨φ', stOrig', .block hBsOrig, hSt', hExt, hM1, hM2⟩
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_loop] at hCalls
    rw [stmtNoMaskEscape_loop] at hEsc
    exact lockstep_sound_loop hRef hP.1.1.1 hP.1.1.2 hP.1.2 hE hEv
      (fun hLoopOpt => evalLoopIters_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt hE hLoopOpt)
  | .allocate _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_allocate] at hCalls
    rw [stmtNoMaskEscape_allocate] at hEsc
    exact lockstep_sound_allocate hRef hP.1.1 hP.1.2 hSt hE hEv
      (fun hStB hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hStB hEB hEvB)
  | .makeBuffer _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_makeBuffer] at hCalls
    rw [stmtNoMaskEscape_makeBuffer] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_sound_makeBuffer hRef hP.1.1.1 hP.1.1.2 hP.1.2 hEsc.1 hSt hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc.2 hSt hEB hEvB)
  | .cloneBuffer sym src _, _, envOrig, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    rw [allCallsInSpec_cloneBuffer] at hCalls
    rw [stmtNoMaskEscape_cloneBuffer] at hEsc
    cases hEv with
    | cloneBuffer hLOpt hBodyOpt =>
      have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) (fun h => h) (fun h => h)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc hSt hE' hBodyOpt
        exact ⟨φ', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .cropBuffer _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropBuffer] at hCalls
    rw [stmtNoMaskEscape_cropBuffer] at hEsc
    exact lockstep_sound_cropBuffer hRef hP.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt hEB hEvB)
  | .cropDim _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropDim] at hCalls
    rw [stmtNoMaskEscape_cropDim] at hEsc
    exact lockstep_sound_cropDim hRef hP.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt hEB hEvB)
  | .sliceBuffer _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceBuffer] at hCalls
    rw [stmtNoMaskEscape_sliceBuffer] at hEsc
    exact lockstep_sound_sliceBuffer hRef hP.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt hEB hEvB)
  | .sliceDim _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceDim] at hCalls
    rw [stmtNoMaskEscape_sliceDim] at hEsc
    exact lockstep_sound_sliceDim hRef hP.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt hEB hEvB)
  | .transpose _ _ _ _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    rw [allCallsInSpec_transpose] at hCalls
    rw [stmtNoMaskEscape_transpose] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_sound_transpose hEsc.1 hE hEv
      (fun hEB hEvB => evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc.2 hSt hEB hEvB)
  | .async _ _ _, _, _, _, _, _, _, _, _, hP, _, _, _, _, _ => by simp [stmtIsPureSeq] at hP
  | .check cond, envOpt, envOrig, stOpt, stOrig, stOpt', φ, _, _,
      hP, _, _, hSt, hE, hEv => by
    cases hEv with
    | check_pass hCondOpt hTr =>
      have hCR := evalExpr_rel rtEnv.exprFns (fun _ => true) cond envOpt envOrig stOpt stOrig hP hE.val_rel
      rw [hCondOpt] at hCR
      cases hCondOrig : evalExpr rtEnv.exprFns (fun _ => true) envOrig stOrig cond with
      | error _ => rw [hCondOrig] at hCR; cases hCR
      | ok pC =>
        rcases pC with ⟨vOrig, st1Orig⟩
        rw [hCondOrig] at hCR; rcases hCR with ⟨hVC, hS1, hT1⟩; subst stOpt'; subst st1Orig
        have hTr2 : vOrig.isTruthy = true := by rw [← valRel_isTruthy hVC]; exact hTr
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ, stOrig, .check_pass (by rw [hFn]; exact hCondOrig) hTr2,
          hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩

theorem evalStmts_lockstep_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} :
    ∀ {ss : List Stmt} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtListIsPureSeq ss = true →
      AllCallsInSpecList spec ss →
      stmtListNoMaskEscape tracked ss = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalStmts rtEnv envOpt stOpt ss (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmts (rtEnvSpec opEnv) envOrig stOrig ss (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, envOrig, _, stOrig, _, φ, _, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOrig, .nil envOrig stOrig, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | _ :: _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    simp only [stmtListNoMaskEscape, Bool.and_eq_true] at hEsc
    cases hEv with
    | cons_ok hS hRest =>
      obtain ⟨φ₁, stOrig₁, hSOrig, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
        evalStmt_lockstep_sound_to_spec hRef hP.1 hCalls.1 hEsc.1 hSt hE hS
      have hE₁ := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt₁ hM1Opt hE
      obtain ⟨φ₂, stOrig₂, hRestOrig, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
        evalStmts_lockstep_sound_to_spec hRef hP.2 hCalls.2 hEsc.2 hSt₁ hE₁ hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hSOrig hRestOrig, hSt₂,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt₁ hExt₂,
        heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

theorem evalLoopIters_lockstep_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} :
    ∀ {sym : Var} {body : Stmt} {iters : List Int} {envOpt envOrig : Env}
      {stOpt stOrig stOpt' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtIsPureSeq body = true →
      AllCallsInSpec spec body →
      stmtNoMaskEscape (tracked.filter (· != sym)) body = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalLoopIters rtEnv envOpt stOpt sym body iters (.ok stOpt') →
      ∃ φ' stOrig',
        EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | sym, body, [], _, envOrig, _, stOrig, _, φ, _, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOrig, .nil envOrig stOrig sym body, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | sym, _, i :: _, _, _, _, _, _, _, _, _, hP, hCalls, hEsc, hSt, hE, hEv => by
    cases hEv with
    | cons_ok hIter hRest =>
      have hEi := envRel_set_int hE sym i
      obtain ⟨φ₁, stOrig₁, hIterOrig, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
        evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc hSt hEi hIter
      have hE₁ := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt₁ hM1Opt hE
      obtain ⟨φ₂, stOrig₂, hRestOrig, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
        evalLoopIters_lockstep_sound_to_spec hRef hP hCalls hEsc hSt₁ hE₁ hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hIterOrig hRestOrig, hSt₂,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt₁ hExt₂,
        heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

end

theorem lockstep_complete_call {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList scalars = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig')) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | call_ok hInOrig hOutOrig hScOrig hRtOp hCbOrig hValidPack =>
    rename_i st1Orig inBufsOrig outBufsOrig scOrig cbOrig hOrig'
    rcases hValidPack with ⟨f, hf, se, opSpec, hKind, hOpSpec, hValOrig, hDefOrig⟩
    obtain ⟨opSpec2, cb, hOpSpec2, hRtOp2, hMatch, hTotal, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
    have hOpEq : opSpec2 = opSpec := Option.some.inj (hOpSpec2.symm.trans hOpSpec)
    subst opSpec2
    have hCbEq : cb = cbOrig := Option.some.inj (hRtOp2.symm.trans hRtOp)
    subst cb
    have hInR := envRel_lookupBuffers hE inSyms
    rw [hInOrig] at hInR
    cases hInOpt : lookupBuffers envOpt inSyms with
    | error _ => rw [hInOpt] at hInR; cases hInR
    | ok inBufsOpt =>
      rw [hInOpt] at hInR; rcases hInR with ⟨hInLen, hInRel⟩
      have hOutR := envRel_lookupBuffers hE outSyms
      rw [hOutOrig] at hOutR
      cases hOutOpt : lookupBuffers envOpt outSyms with
      | error _ => rw [hOutOpt] at hOutR; cases hOutR
      | ok outBufsOpt =>
        rw [hOutOpt] at hOutR; rcases hOutR with ⟨hOutLen, hOutRel⟩
        have hScR := evalIntExprList_rel rtEnv.exprFns (fun _ => true) scalars envOpt envOrig stOpt stOrig hP hE.val_rel
        rw [hScOrig] at hScR
        cases hScOpt : evalIntExprList rtEnv.exprFns (fun _ => true) envOpt stOpt scalars with
        | error _ => rw [hScOpt] at hScR; cases hScR
        | ok scPOpt =>
          rcases scPOpt with ⟨scOpt, st1Opt⟩
          rw [hScOpt] at hScR; rcases hScR with ⟨hScEq, hSt1Eq, hSt2Eq⟩
          subst st1Opt; subst st1Orig; subst scOpt
          have hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
              inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob →
              ib.isEmpty = false → ob.isEmpty = false →
              ib.backing = .alloc id → ob.backing = .alloc id →
              attrs.allowsInPlace j i f.inputs.length = true := by
            intro i j ib ob id1 hi hj hNeI hNeO hBkI hBkO
            have hi' : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1
            have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
            have hBI := (hInRel i _ _ hi (List.getElem?_eq_getElem hi')).1
            have hBO := (hOutRel j _ _ hj (List.getElem?_eq_getElem hj')).1
            have hbrI := hBI.2.2.2; rw [hBkI] at hbrI
            have hbrO := hBO.2.2.2; rw [hBkO] at hbrO
            cases hbI' : inBufsOrig[i].backing <;> simp [hbI', BackingRel] at hbrI
            cases hbO' : outBufsOrig[j].backing <;> simp [hbO', BackingRel] at hbrO
            rename_i id2a id2b
            have hEq2 : id2a = id2b := Option.some.inj (hbrI.symm.trans hbrO)
            subst id2b
            exact hValOrig.2.2.2.2.2.2 i j _ _ id2a (List.getElem?_eq_getElem hi') (List.getElem?_eq_getElem hj')
              ((bufRel_isEmpty hBI).symm.trans hNeI) ((bufRel_isEmpty hBO).symm.trans hNeO) hbI' hbO'
          have hOutInitLive : ∀ ob ∈ outBufsOpt, ∀ id a,
              ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true := by
            intro ob hob id a hBk hLt hG
            obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
            have hj' : j < outBufsOrig.length := hOutLen ▸ hj
            exact (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.2.2 id a hBk hLt hG
          obtain ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hMetaOpt, hMetaOrig⟩ :=
            cb_valid_step_of_rel hSt.1 hMatch hTotal hCbOrig hValOrig hDefOrig hInLen
              (fun i b1 b2 h1 h2 => ⟨(hInRel i b1 b2 h1 h2).1, (hInRel i b1 b2 h1 h2).2.1⟩)
              hOutLen (fun j b1 b2 h1 h2 => (hOutRel j b1 b2 h1 h2).1)
              hInPlaceOk hOutInitLive
              (fun id hid => ⟨(hSt.1.init_fixed id hid).1, (hSt.1.init_fixed id hid).2.1⟩)
              hSt.1.dom_lt hSt.1.inj hSt.1.mask_fresh
              (fun i1 i2 a1 a2 hφ hg1 hg2 =>
                let hAR := hSt.1.alloc_rel i1 i2 a1 a2 hφ hg1 hg2
                ⟨hAR.1, fun hAl k hk _ => hAR.2 hAl k hk⟩)
          exact ⟨φ, { stOpt with heap := hOpt' },
            .call_ok hInOpt hOutOpt hScOpt hRtOp hCbOpt ⟨f, hf, se, opSpec, hKind, hOpSpec, hValOpt, hDefOpt⟩,
            ⟨hH', hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩, phiExt_refl _ _ _, hMetaOpt, hMetaOrig⟩

theorem lockstep_complete_copy {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat}
    {copyOp : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList srcX = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOrig')) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | copy_ok hSrcOrig hDstOrig hPadOrig hExecOrig =>
    rename_i srcOrig dstOrig padOrig?
    have hSrcR := envRel_lookupBuf hE src; rw [hSrcOrig] at hSrcR
    cases hSrcOpt : envOpt.lookupBuf src with
    | none => rw [hSrcOpt] at hSrcR; cases hSrcR
    | some srcOpt =>
      rw [hSrcOpt] at hSrcR; rcases hSrcR with ⟨hSrcB, hSrcM, _, _⟩
      have hDstR := envRel_lookupBuf hE dst; rw [hDstOrig] at hDstR
      cases hDstOpt : envOpt.lookupBuf dst with
      | none => rw [hDstOpt] at hDstR; cases hDstR
      | some dstOpt =>
        rw [hDstOpt] at hDstR; rcases hDstR with ⟨hDstB, _, _, _⟩
        obtain ⟨padOpt?, hPadOpt, hPadRel⟩ := padPair_complete hE pad? padOrig? (by cases pad? <;> exact hPadOrig)
        have hExR := execCopyStmt_rel (dstX := dstX) (padOpt? := padOpt?) (padOrig? := padOrig?)
          rtEnv.exprFns (fun _ => true) hP hSt hE hSrcB hSrcM hDstB
          (by cases padOpt? <;> cases padOrig? <;> exact hPadRel)
        rw [hExecOrig] at hExR
        cases hExecOpt : execCopyStmt rtEnv.exprFns (fun _ => true) envOpt stOpt srcOpt srcX dstOpt dstX padOpt? with
        | error _ => rw [hExecOpt] at hExR; cases hExR
        | ok stOpt' =>
          rw [hExecOpt] at hExR; rcases hExR with ⟨hSt', hMetaOpt, hMetaOrig⟩
          exact ⟨φ, stOpt', .copy_ok hSrcOpt hDstOpt (by cases pad? <;> exact hPadOpt) hExecOpt, hSt',
            phiExt_refl _ _ _, hMetaOpt, hMetaOrig⟩

theorem lockstep_complete_allocate {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat}
    {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPEs : isPureExpr es = true) (hPDims : dims.all isPureDimExpr = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.allocate sym storage es dims body) (.ok stOrig'))
    (ihBody : ∀ {envOpt' envOrig' : Env} {stOpt₁ stOrig₁ stOrig₂ : RuntimeState}
        {φ₁ : AllocId → Option AllocId},
      StateRel n₀ φ₁ mask stOpt₁ stOrig₁ →
      EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) stOpt₁.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig₁ body (.ok stOrig₂) →
      ∃ φ' stOpt₂,
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt₁ body (.ok stOpt₂) ∧
        StateRel n₀ φ' mask stOpt₂ stOrig₂ ∧
        PhiExt stOpt₁.heap stOrig₁.heap φ₁ φ' ∧
        HeapMetaPreserved stOpt₁.heap stOpt₂.heap ∧
        HeapMetaPreserved stOrig₁.heap stOrig₂.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.allocate sym storage es dims body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
  cases hEv with
  | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
    rename_i st1Orig st2Orig elemSize rawDims idOrig bufOrig hAllocOrigH outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOrig =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
      subst stOrig'
      have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPEs hE.val_rel
      rw [hEsOrig] at hEsR
      cases hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt es with
      | error _ => rw [hEsOpt] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOpt, st1Opt⟩
        rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
        rw [hDimsOrig] at hDR
        cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dims 1 DimVal.unfolded with
        | error _ => rw [hDOpt] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOpt, st2Opt⟩
          rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst dimsOpt
          have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts rawDims) elemSize storage
          rw [hAllocOrig] at hAS
          rcases hAS with ⟨hHAlloc, hExtAlloc, hMetaOptAlloc, hMetaOrigAlloc, hBufAlloc, hMaskAlloc⟩
          set rOpt := stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage
          have hIdOrigEq : idOrig = ⟨stOrig.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
          have hGeIdOpt : n₀ ≤ rOpt.1.id := hSt.1.n0_le_opt
          have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMetaOptAlloc hE
          have hEBody := envRel_set_buf_unmasked hEAlloc sym hBufAlloc
            (fun id hBk k => by
              have hEqId : id = rOpt.1 := by simp [rOpt, Heap.alloc] at hBk; exact hBk.symm
              subst hEqId; exact hMaskAlloc k)
            (bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts rawDims) elemSize storage)
            (fun id _ hBk hLt _ => by
              have hEqId : id = rOpt.1 := by simp [rOpt, Heap.alloc] at hBk; exact hBk.symm
              subst hEqId; omega)
          have hStAlloc : StateRel n₀ _ mask { stOpt with heap := rOpt.2.2 } { stOrig with heap := hAllocOrigH } :=
            ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
          obtain ⟨φ', stBodyOpt, hBodyOpt, hStBody', hExtBody, hMetaOptBody, hMetaOrigBody⟩ :=
            ihBody hStAlloc hEBody hBodyOrig
          have hφId : φ' rOpt.1 = some idOrig := hExtBody.1 rOpt.1 idOrig (by simp)
          have hHFree := heapRel_freeIfAlive_sync hStBody'.1 hφId hGeIdOpt
          have hMetaOptAll : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive rOpt.1) :=
            heapMetaPreserved_freeIfAlive_of_ge
              (heapMetaPreserved_trans hMetaOptAlloc hMetaOptBody) (Nat.le_refl _)
          have hMetaOrigAll : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idOrig) :=
            heapMetaPreserved_freeIfAlive_of_ge
              (heapMetaPreserved_trans hMetaOrigAlloc hMetaOrigBody) (by rw [hIdOrigEq])
          refine ⟨φ', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive rOpt.1 }, ?_,
            ⟨hHFree, hStBody'.2.1, hStBody'.2.2.1, hStBody'.2.2.2⟩,
            phiExt_trans (heapMetaPreserved_length_le hMetaOptAlloc)
              (heapMetaPreserved_length_le hMetaOrigAlloc) hExtAlloc hExtBody,
            hMetaOptAll, hMetaOrigAll⟩
          exact EvalStmtValid.allocate_ok hEsOpt hDOpt hEsGe hDimsOk
            (rfl : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (rOpt.1, rOpt.2.1, rOpt.2.2))
            hBodyOpt

theorem lockstep_complete_makeBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat}
    {sym : Var} {baseE? esE? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBase : isPureOptExpr baseE? = true) (hPEs : isPureOptExpr esE? = true)
    (hPDims : dims.all isPureDimExpr = true)
    (hEscBase : optExprMentionsAny tracked baseE? = false)
    (_hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.makeBuffer sym baseE? esE? dims body) (.ok stOrig'))
    (ihBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.makeBuffer sym baseE? esE? dims body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
    rename_i st1Orig st2Orig st3Orig esV baseOrig? rawDims bufOrig
    have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) 0 hPEs hE.val_rel
    rw [hEsOrig] at hEsR
    cases hEsOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esE? 0 with
    | error _ => rw [hEsOpt] at hEsR; cases hEsR
    | ok pEs =>
      rcases pEs with ⟨esOpt, st1Opt⟩
      rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
      obtain ⟨baseOpt?, hSt2Eq, hBaseOpt, hBaseRel, hBaseProps⟩ :=
        basePair_complete rtEnv.exprFns (fun _ => true) hE baseE? baseOrig? hPBase hEscBase (by cases baseE? <;> exact hBaseOrig)
      subst st2Orig
      have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
      rw [hDimsOrig] at hDR
      cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dims 1 DimVal.unfolded with
      | error _ => rw [hDOpt] at hDR; cases hDR
      | ok pD =>
        rcases pD with ⟨dimsOpt, st3Opt⟩
        rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst dimsOpt
        have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
          esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
        rw [hBuildOrig] at hMR
        cases hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims with
        | error _ => rw [hBuildOpt] at hMR; cases hMR
        | ok bufOpt =>
          rw [hBuildOpt] at hMR
          have hValOpt : bufOpt.validate = true := by
            unfold BufferVal.validate at hValOrig ⊢; rw [hMR.1, hMR.2.1]; exact hValOrig
          have hEBody := envRel_set_buf_unmasked hE sym hMR
            (fun id hBk k => by
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · rw [hN] at hBk; cases hBk
              · exact (hBaseProps p hp).1 id (hEqB ▸ hBk) k)
            (bufCoordMapInRange_makeBuffer hBuildOpt)
            (fun id a hBk hLt hG => by
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · rw [hN] at hBk; cases hBk
              · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hMetaOpt, hMetaOrig⟩ := ihBody hEBody hBodyOrig
          refine ⟨φ', stOpt', .makeBuffer_ok hEsOpt ?_ hDOpt hBuildOpt hValOpt hBodyOpt,
            hSt', hExt, hMetaOpt, hMetaOrig⟩
          cases baseE? with
          | none => exact hBaseOpt
          | some _ => exact hBaseOpt

theorem lockstep_complete_let {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPLets : isPureExprLets lets = true)
    (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.letStmt lets body isCl isCo maxS) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)))
        stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.letStmt lets body isCl isCo maxS) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | let_stmt hLetsOrig hBodyOrig =>
    rename_i envOrig₁ st1Orig
    have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hPLets hE.val_rel
    rw [hLetsOrig] at hLR
    cases hLetsOpt : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt stOpt lets with
    | error _ => rw [hLetsOpt] at hLR; cases hLR
    | ok pOpt =>
      rcases pOpt with ⟨envOpt₁, st1Opt⟩
      rw [hLetsOpt] at hLR; rcases hLR with ⟨_, hSt1Eq, hSt2Eq⟩; subst st1Opt; subst st1Orig
      have hE' := envRel_applyLetEnv isCl hPLets hNotMent hE hLetsOpt hLetsOrig
      obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
      exact ⟨φ', stOpt', .let_stmt hLetsOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_loop {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPMw : isPureExpr mw = true) (hPBnd : isPureIntervalExpr bounds = true)
    (hPStep : isPureOptExpr step? = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.loop sym mw bounds step? body) (.ok stOrig'))
    (hLoop : ∀ {iters : List Int},
      EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
      ∃ φ' stOpt',
        EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body iters (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.loop sym mw bounds step? body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | loop hMwOrig hBndOrig hStepOrig hIters hLoopOrig =>
    rename_i st1Orig st2Orig st3Orig mwV stepV ivV iters
    have hMwR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
      (stOpt := stOpt) (stOrig := stOrig) hPMw hE.val_rel
    rw [hMwOrig] at hMwR
    cases hMwOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt mw with
    | error _ => rw [hMwOpt] at hMwR; cases hMwR
    | ok pMw =>
      rcases pMw with ⟨mwOpt, st1Opt⟩
      rw [hMwOpt] at hMwR; rcases hMwR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
      have hBndR := evalIntervalExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPBnd hE.val_rel
      rw [hBndOrig] at hBndR
      cases hBndOpt : evalIntervalExpr rtEnv.exprFns (fun _ => true) envOpt stOpt bounds with
      | error _ => rw [hBndOpt] at hBndR; cases hBndR
      | ok pBnd =>
        rcases pBnd with ⟨ivOpt, st2Opt⟩
        rw [hBndOpt] at hBndR; rcases hBndR with ⟨hIvEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst ivOpt
        have hStpR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 hPStep hE.val_rel
        rw [hStepOrig] at hStpR
        cases hStpOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt step? 1 with
        | error _ => rw [hStpOpt] at hStpR; cases hStpR
        | ok pStp =>
          rcases pStp with ⟨stpOpt, st3Opt⟩
          rw [hStpOpt] at hStpR; rcases hStpR with ⟨hStpEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst stpOpt
          obtain ⟨φ', stOpt', hLoopOpt, hSt', hExt, hM1, hM2⟩ := hLoop hLoopOrig
          exact ⟨φ', stOpt', .loop hMwOpt hBndOpt hStpOpt hIters hLoopOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_cropBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {bounds : BoxExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : bounds.all isPureIntervalExpr = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.cropBuffer sym src bounds body) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.cropBuffer sym src bounds body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | cropBuffer hLOrig hBndOrig hBodyOrig =>
    rename_i st1Orig srcOrig evBndsOrig
    have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
    cases hLOpt : envOpt.lookupBuf src with
    | none => rw [hLOpt] at hLR; cases hLR
    | some srcOpt =>
      rw [hLOpt] at hLR
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPBnd hE.val_rel
      rw [hBndOrig] at hBR
      cases hBndOpt : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOpt stOpt bounds with
      | error _ => rw [hBndOpt] at hBR; cases hBR
      | ok pBnd =>
        rcases pBnd with ⟨evBndsOpt, st1Opt⟩
        rw [hBndOpt] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBndsOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBndsOrig)
          (fun _ hBk => (backing_of_cropBuffer srcOpt evBndsOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_cropBuffer hM evBndsOrig)
          (fun hR => bufCoordMapInRange_cropBuffer hR evBndsOrig)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
        exact ⟨φ', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_cropDim {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : isPureIntervalExpr bounds = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.cropDim sym src dim bounds body) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.cropDim sym src dim bounds body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | cropDim hLOrig hIvOrig hBodyOrig =>
    rename_i st1Orig srcOrig ivOrig
    have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
    cases hLOpt : envOpt.lookupBuf src with
    | none => rw [hLOpt] at hLR; cases hLR
    | some srcOpt =>
      rw [hLOpt] at hLR
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hLR.1.2.1]
      have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) (srcOpt.dim dim).bounds hPBnd hE.val_rel
      rw [← hDefEq] at hIvOrig
      rw [hIvOrig] at hIvR
      cases hIvOpt : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOpt stOpt bounds (srcOpt.dim dim).bounds with
      | error _ => rw [hIvOpt] at hIvR; cases hIvR
      | ok pIv =>
        rcases pIv with ⟨ivOpt, st1Opt⟩
        rw [hIvOpt] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivOrig.min ivOrig.max)
          (fun _ hBk => (backing_of_cropDim srcOpt dim ivOrig.min ivOrig.max).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_cropDim hM dim ivOrig.min ivOrig.max)
          (fun hR => bufCoordMapInRange_cropDim hR dim ivOrig.min ivOrig.max)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
        exact ⟨φ', stOpt', .cropDim hLOpt hIvOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_sliceBuffer {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExprOptList atCoords = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.sliceBuffer sym src atCoords body) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.sliceBuffer sym src atCoords body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | sliceBuffer hLOrig hAtOrig hBodyOrig =>
    rename_i st1Orig srcOrig valsOrig
    have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
    cases hLOpt : envOpt.lookupBuf src with
    | none => rw [hLOpt] at hLR; cases hLR
    | some srcOpt =>
      rw [hLOpt] at hLR
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hPAt hE.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOpt stOpt atCoords with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pAt =>
        rcases pAt with ⟨valsOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAtEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst valsOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceBuffer hLR.1 valsOrig)
          (fun _ hBk => (backing_of_sliceBuffer srcOpt valsOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_sliceBuffer hM hLR.2.2.1 valsOrig)
          (fun hR => bufCoordMapInRange_sliceBuffer hR valsOrig)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
        exact ⟨φ', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_sliceDim {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExpr atCoord = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.sliceDim sym src dim atCoord body) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask
        (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym))
        stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.sliceDim sym src dim atCoord body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | sliceDim hLOrig hAtOrig hBodyOrig =>
    rename_i st1Orig srcOrig atValOrig
    have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
    cases hLOpt : envOpt.lookupBuf src with
    | none => rw [hLOpt] at hLR; cases hLR
    | some srcOpt =>
      rw [hLOpt] at hLR
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPAt hE.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt atCoord with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pAt =>
        rcases pAt with ⟨atValOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAtEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atValOpt
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atValOrig)
          (fun _ hBk => (backing_of_sliceDim srcOpt dim atValOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
          (fun hM => bufMaskOk_sliceDim hM hLR.2.2.1 dim atValOrig)
          (fun hR => bufCoordMapInRange_sliceDim hR dim atValOrig)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
        exact ⟨φ', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

theorem lockstep_complete_transpose {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {n₀ : Nat} {sym src : Var} {perm : List (Option Nat)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hNotTr : varIn tracked src = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.transpose sym src perm body) (.ok stOrig'))
    (hBody : ∀ {envOpt' envOrig' : Env},
      EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt' stOpt body (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.transpose sym src perm body) (.ok stOpt') ∧
      StateRel n₀ φ' mask stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | transpose hLOrig hBodyOrig =>
    have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
    cases hLOpt : envOpt.lookupBuf src with
    | none => rw [hLOpt] at hLR; cases hLR
    | some srcOpt =>
      rw [hLOpt] at hLR; rcases hLR with ⟨hB, _, _, hIL⟩
      have hSrcEq : envOpt src = some (.buf srcOpt) := by
        unfold Env.lookupBuf at hLOpt; cases hv : envOpt src with | none => simp [hv] at hLOpt | some rv =>
        rw [hv, Option.bind_some] at hLOpt; cases rv <;> simp [RuntimeVal.asBuf?] at hLOpt; subst hLOpt; rfl
      have hE' := envRel_set_buf_unmasked hE sym (bufRel_transpose hB perm)
        (fun id hBk k => hE.tracked_ok src (.buf srcOpt) hSrcEq (varIn_eq_false.mp hNotTr) id hBk k)
        (bufCoordMapInRange_transpose srcOpt perm) hIL
      obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ := hBody hE' hBodyOrig
      exact ⟨φ', stOpt', .transpose hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩

/- Mutual lockstep completeness transport (`EvalStmtValid rtEnv` on `orig` → `EvalStmtValid rtEnv` on `opt`). -/
mutual

theorem evalStmtValid_lockstep_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} :
    ∀ {s : Stmt} {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtIsPureSeq s = true →
      stmtNoMaskEscape tracked s = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt stOpt s (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .nop, envOpt, _, stOpt, stOrig, _, φ, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOpt, .nop envOpt stOpt, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, hP, _, hSt, hE, hEv =>
    lockstep_complete_call hRef hP hSt hE hEv
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, hP, _, hSt, hE, hEv =>
    lockstep_complete_copy hP hSt hE hEv
  | .letStmt _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_let] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_complete_let hP.1 hEsc.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc.2 hSt hEB hEvB)
  | .block _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_block] at hP
    rw [stmtNoMaskEscape_block] at hEsc
    cases hEv with
    | block hBs =>
      obtain ⟨φ', stOpt', hBsOpt, hSt', hExt, hM1, hM2⟩ :=
        evalStmtsValid_lockstep_complete hRef hP hEsc hSt hE hBs
      exact ⟨φ', stOpt', .block hBsOpt, hSt', hExt, hM1, hM2⟩
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_loop] at hEsc
    exact lockstep_complete_loop hP.1.1.1 hP.1.1.2 hP.1.2 hE hEv
      (fun hLoopOrig => evalLoopItersValid_lockstep_complete hRef hP.2 hEsc hSt hE hLoopOrig)
  | .allocate _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_allocate] at hEsc
    exact lockstep_complete_allocate hP.1.1 hP.1.2 hSt hE hEv
      (fun hStB hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc hStB hEB hEvB)
  | .makeBuffer _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_makeBuffer] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_complete_makeBuffer hP.1.1.1 hP.1.1.2 hP.1.2 hEsc.1 hSt hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc.2 hSt hEB hEvB)
  | .cloneBuffer sym src _, envOpt, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    rw [stmtNoMaskEscape_cloneBuffer] at hEsc
    cases hEv with
    | cloneBuffer hLOrig hBodyOrig =>
      have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) (fun h => h) (fun h => h)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          evalStmtValid_lockstep_complete hRef hP hEsc hSt hE' hBodyOrig
        exact ⟨φ', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .cropBuffer _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropBuffer] at hEsc
    exact lockstep_complete_cropBuffer hP.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt hEB hEvB)
  | .cropDim _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropDim] at hEsc
    exact lockstep_complete_cropDim hP.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt hEB hEvB)
  | .sliceBuffer _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceBuffer] at hEsc
    exact lockstep_complete_sliceBuffer hP.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt hEB hEvB)
  | .sliceDim _ _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceDim] at hEsc
    exact lockstep_complete_sliceDim hP.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt hEB hEvB)
  | .transpose _ _ _ _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    rw [stmtNoMaskEscape_transpose] at hEsc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_complete_transpose hEsc.1 hE hEv
      (fun hEB hEvB => evalStmtValid_lockstep_complete hRef hP hEsc.2 hSt hEB hEvB)
  | .async _ _ _, _, _, _, _, _, _, _, _, hP, _, _, _, _ => by simp [stmtIsPureSeq] at hP
  | .check cond, envOpt, envOrig, stOpt, stOrig, stOrig', φ, _, _,
      hP, _, hSt, hE, hEv => by
    cases hEv with
    | check_ok hCondOrig hTr =>
      have hCR := evalExpr_rel rtEnv.exprFns (fun _ => true) cond envOpt envOrig stOpt stOrig hP hE.val_rel
      rw [hCondOrig] at hCR
      cases hCondOpt : evalExpr rtEnv.exprFns (fun _ => true) envOpt stOpt cond with
      | error _ => rw [hCondOpt] at hCR; cases hCR
      | ok pC =>
        rcases pC with ⟨vOpt, st1Opt⟩
        rw [hCondOpt] at hCR; rcases hCR with ⟨hVC, hS1, hT1⟩; subst st1Opt; subst stOrig'
        have hTr1 : vOpt.isTruthy = true := by rw [valRel_isTruthy hVC]; exact hTr
        exact ⟨φ, stOpt, .check_ok hCondOpt hTr1,
          hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩

theorem evalStmtsValid_lockstep_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} :
    ∀ {ss : List Stmt} {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtListIsPureSeq ss = true →
      stmtListNoMaskEscape tracked ss = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalStmtsValid opEnv spec rtEnv envOrig stOrig ss (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtsValid opEnv spec rtEnv envOpt stOpt ss (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], envOpt, _, stOpt, _, _, φ, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOpt, .nil envOpt stOpt, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | _ :: _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    simp only [stmtListNoMaskEscape, Bool.and_eq_true] at hEsc
    cases hEv with
    | cons_ok hS hRest =>
      obtain ⟨φ₁, stOpt₁, hSOpt, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
        evalStmtValid_lockstep_complete hRef hP.1 hEsc.1 hSt hE hS
      have hE₁ := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt₁ hM1Opt hE
      obtain ⟨φ₂, stOpt₂, hRestOpt, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
        evalStmtsValid_lockstep_complete hRef hP.2 hEsc.2 hSt₁ hE₁ hRest
      exact ⟨φ₂, stOpt₂, .cons_ok hSOpt hRestOpt, hSt₂,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt₁ hExt₂,
        heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

theorem evalLoopItersValid_lockstep_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} :
    ∀ {sym : Var} {body : Stmt} {iters : List Int} {envOpt envOrig : Env}
      {stOpt stOrig stOrig' : RuntimeState}
      {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var},
      stmtIsPureSeq body = true →
      stmtNoMaskEscape (tracked.filter (· != sym)) body = true →
      StateRel n₀ φ mask stOpt stOrig →
      EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
      ∃ φ' stOpt',
        EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body iters (.ok stOpt') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | sym, body, [], envOpt, _, stOpt, _, _, φ, _, _, _, _, hSt, _, hEv => by
    cases hEv
    exact ⟨φ, stOpt, .nil envOpt stOpt sym body, hSt, phiExt_refl _ _ _,
      heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
  | sym, _, i :: _, _, _, _, _, _, _, _, _, hP, hEsc, hSt, hE, hEv => by
    cases hEv with
    | cons_ok hIter hRest =>
      have hEi := envRel_set_int hE sym i
      obtain ⟨φ₁, stOpt₁, hIterOpt, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
        evalStmtValid_lockstep_complete hRef hP hEsc hSt hEi hIter
      have hE₁ := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt₁ hM1Opt hE
      obtain ⟨φ₂, stOpt₂, hRestOpt, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
        evalLoopItersValid_lockstep_complete hRef hP hEsc hSt₁ hE₁ hRest
      exact ⟨φ₂, stOpt₂, .cons_ok hIterOpt hRestOpt, hSt₂,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt₁ hExt₂,
        heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

end

/-! ### Section 4: Redex 2-Phase Bisimulation (`checkStmtsForInPlace`, `checkBodyBForInPlace`, `tryAliasTarget`) -/

/-! #### 4.1 Environment Congruence, `eraseVars`, and Empty-Tracked Mask Escape -/

theorem stmtMentionsVar_call (v : Var) (opId : OpId) (ins outs : List Var)
    (scalars : List Expr) (attrs : CallAttrs) :
    stmtMentionsVar v (.callStmt opId ins outs scalars attrs) =
      (ins.any (· == v) || outs.any (· == v) || exprMentionsVarList v scalars) := rfl

theorem stmtMentionsVar_copy (v : Var) (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) (dstX : List Var) (pad? : Option Var) :
    stmtMentionsVar v (.copyStmt copyOp src srcX dst dstX pad?) =
      ((src == v) || exprMentionsVarList v srcX || (dst == v) || dstX.any (· == v) ||
       (match pad? with | some p => p == v | none => false)) := rfl

theorem stmtMentionsVar_let (v : Var) (lets : List (Var × Expr)) (body : Stmt)
    (isCl isCo : Bool) (maxS : Option Nat) :
    stmtMentionsVar v (.letStmt lets body isCl isCo maxS) =
      (lets.any (fun (w, e) => w == v || exprMentionsVar v e) || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_block (v : Var) (stmts : List Stmt) :
    stmtMentionsVar v (.block stmts) = stmtListMentionsVar v stmts := rfl

theorem stmtMentionsVar_loop (v sym : Var) (mw : Expr) (bounds : IntervalExpr)
    (step? : Option Expr) (body : Stmt) :
    stmtMentionsVar v (.loop sym mw bounds step? body) =
      ((sym == v) || exprMentionsVar v mw || intervalMentionsVar v bounds ||
       (match step? with | some e => exprMentionsVar v e | none => false) ||
       stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_allocate (v sym : Var) (st : MemoryType) (es : Expr)
    (dims : List DimExpr) (body : Stmt) :
    stmtMentionsVar v (.allocate sym st es dims body) =
      ((sym == v) || exprMentionsVar v es || dims.any (dimExprMentionsVar v) ||
       stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_makeBuffer (v sym : Var) (base? es? : Option Expr)
    (dims : List DimExpr) (body : Stmt) :
    stmtMentionsVar v (.makeBuffer sym base? es? dims body) =
      ((sym == v) ||
       (match base? with | some e => exprMentionsVar v e | none => false) ||
       (match es? with | some e => exprMentionsVar v e | none => false) ||
       dims.any (dimExprMentionsVar v) || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_cloneBuffer (v sym src : Var) (body : Stmt) :
    stmtMentionsVar v (.cloneBuffer sym src body) =
      ((sym == v) || (src == v) || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_cropBuffer (v sym src : Var) (bounds : BoxExpr) (body : Stmt) :
    stmtMentionsVar v (.cropBuffer sym src bounds body) =
      ((sym == v) || (src == v) || bounds.any (intervalMentionsVar v) || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_cropDim (v sym src : Var) (dim : Nat) (bounds : IntervalExpr) (body : Stmt) :
    stmtMentionsVar v (.cropDim sym src dim bounds body) =
      ((sym == v) || (src == v) || intervalMentionsVar v bounds || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_sliceBuffer (v sym src : Var) (atCoords : List (Option Expr)) (body : Stmt) :
    stmtMentionsVar v (.sliceBuffer sym src atCoords body) =
      ((sym == v) || (src == v) || exprMentionsVarOptList v atCoords || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_sliceDim (v sym src : Var) (dim : Nat) (atCoord : Expr) (body : Stmt) :
    stmtMentionsVar v (.sliceDim sym src dim atCoord body) =
      ((sym == v) || (src == v) || exprMentionsVar v atCoord || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_transpose (v sym src : Var) (perm : List (Option Nat)) (body : Stmt) :
    stmtMentionsVar v (.transpose sym src perm body) =
      ((sym == v) || (src == v) || stmtMentionsVar v body) := rfl

theorem stmtMentionsVar_check (v : Var) (cond : Expr) :
    stmtMentionsVar v (.check cond) = exprMentionsVar v cond := rfl

theorem stmtListMentionsVar_cons (v : Var) (s : Stmt) (rest : List Stmt) :
    stmtListMentionsVar v (s :: rest) = (stmtMentionsVar v s || stmtListMentionsVar v rest) := rfl

theorem exprMentionsVarLets_imp_any (v : Var) :
    ∀ (lets : List (Var × Expr)),
      exprMentionsVarLets v lets = true →
      lets.any (fun (w, e) => w == v || exprMentionsVar v e) = true
  | [], h => by simp [exprMentionsVarLets] at h
  | (w, e) :: rest, h => by
    simp only [exprMentionsVarLets, Bool.or_eq_true] at h
    simp only [List.any_cons, Bool.or_eq_true]
    rcases h with he | hrest
    · exact Or.inl (Or.inr he)
    · exact Or.inr (exprMentionsVarLets_imp_any v rest hrest)

theorem evalIntExpr_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e : Expr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, exprMentionsVar v e = true → env₁ v = env₂ v) :
    evalIntExpr fnEnv td env₁ st e = evalIntExpr fnEnv td env₂ st e := by
  unfold evalIntExpr
  rw [evalExpr_env_congr_mentions fnEnv td e env₁ env₂ st h]

theorem evalOptIntExpr_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e? : Option Expr} {env₁ env₂ : Env} (st : RuntimeState) (defVal : Int)
    (h : ∀ v, (match e? with | some e => exprMentionsVar v e | none => false) = true → env₁ v = env₂ v) :
    evalOptIntExpr fnEnv td env₁ st e? defVal = evalOptIntExpr fnEnv td env₂ st e? defVal := by
  cases e? with
  | none => rfl
  | some e => exact evalIntExpr_env_congr_mentions fnEnv td st h

theorem evalIntervalExpr_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalIntervalExpr fnEnv td env₁ st iv = evalIntervalExpr fnEnv td env₂ st iv := by
  rcases iv with ⟨min?, max?⟩
  unfold evalIntervalExpr; dsimp only
  cases min? with
  | none => rfl
  | some lo =>
    cases max? with
    | none => rfl
    | some hi =>
      dsimp only [bind, Except.bind]
      rw [evalIntExpr_env_congr_mentions fnEnv td st (fun v hv => h v (by simp [intervalMentionsVar, hv]))]
      cases evalIntExpr fnEnv td env₂ st lo with
      | error _ => rfl
      | ok p =>
        rcases p with ⟨v1, st1⟩
        dsimp only
        rw [evalIntExpr_env_congr_mentions fnEnv td st1 (fun v hv => h v (by simp [intervalMentionsVar, hv]))]

theorem evalIntervalExprWithDefault_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState) (defIv : Interval)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalIntervalExprWithDefault fnEnv td env₁ st iv defIv =
    evalIntervalExprWithDefault fnEnv td env₂ st iv defIv := by
  rcases iv with ⟨min?, max?⟩
  unfold evalIntervalExprWithDefault; dsimp only [bind, Except.bind]
  rw [evalOptIntExpr_env_congr_mentions fnEnv td st defIv.min (fun v hv => h v (by
    cases min? <;> simp [intervalMentionsVar] at hv ⊢; exact Or.inl hv))]
  cases evalOptIntExpr fnEnv td env₂ st min? defIv.min with
  | error _ => rfl
  | ok p =>
    rcases p with ⟨v1, st1⟩
    dsimp only
    rw [evalOptIntExpr_env_congr_mentions fnEnv td st1 defIv.max (fun v hv => h v (by
      cases max? <;> simp [intervalMentionsVar] at hv ⊢; exact Or.inr hv))]

theorem evalOptIntervalExpr_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalOptIntervalExpr fnEnv td env₁ st iv = evalOptIntervalExpr fnEnv td env₂ st iv := by
  rcases iv with ⟨min?, max?⟩
  unfold evalOptIntervalExpr; dsimp only [bind, Except.bind]
  cases min? with
  | none =>
    cases max? with
    | none => rfl
    | some hi =>
      dsimp only
      rw [evalIntExpr_env_congr_mentions fnEnv td st (fun v hv => h v (by simp [intervalMentionsVar, hv]))]
  | some lo =>
    dsimp only
    rw [evalIntExpr_env_congr_mentions fnEnv td st (fun v hv => h v (by simp [intervalMentionsVar, hv]))]
    cases evalIntExpr fnEnv td env₂ st lo with
    | error _ => rfl
    | ok p =>
      rcases p with ⟨v1, st1⟩
      dsimp only
      cases max? with
      | none => rfl
      | some hi =>
        dsimp only
        rw [evalIntExpr_env_congr_mentions fnEnv td st1 (fun v hv => h v (by simp [intervalMentionsVar, hv]))]

theorem evalOptIntervalList_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {bounds : BoxExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, bounds.any (intervalMentionsVar v) = true → env₁ v = env₂ v) :
    evalOptIntervalList fnEnv td env₁ st bounds = evalOptIntervalList fnEnv td env₂ st bounds := by
  unfold evalOptIntervalList
  suffices ∀ (bs : BoxExpr) (acc : List (Option Int × Option Int)) (s : RuntimeState),
      (∀ v, bs.any (intervalMentionsVar v) = true → env₁ v = env₂ v) →
      bs.foldlM (fun (acc, s) iv => do let (pair, s') ← evalOptIntervalExpr fnEnv td env₁ s iv; .ok (acc ++ [pair], s')) (acc, s) =
      bs.foldlM (fun (acc, s) iv => do let (pair, s') ← evalOptIntervalExpr fnEnv td env₂ s iv; .ok (acc ++ [pair], s')) (acc, s) from
    this bounds [] st h
  intro bs; induction bs with
  | nil => intro _ _ _; rfl
  | cons iv rest ih =>
    intro acc s hB
    simp only [List.foldlM_cons, bind, Except.bind]
    rw [evalOptIntervalExpr_env_congr_mentions fnEnv td s (fun v hv => hB v (by simp [hv]))]
    cases evalOptIntervalExpr fnEnv td env₂ s iv with
    | error _ => rfl
    | ok p => exact ih _ _ (fun v hv => hB v (by simp [hv]))

theorem evalDimExpr_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {de : DimExpr} {env₁ env₂ : Env} (st : RuntimeState) (ds df : Int)
    (h : ∀ v, dimExprMentionsVar v de = true → env₁ v = env₂ v) :
    evalDimExpr fnEnv td env₁ st de ds df = evalDimExpr fnEnv td env₂ st de ds df := by
  rcases de with ⟨b, str?, fl?⟩
  unfold evalDimExpr; dsimp only [bind, Except.bind]
  rw [evalIntervalExpr_env_congr_mentions fnEnv td st (fun v hv => h v (by simp [dimExprMentionsVar, hv]))]
  cases evalIntervalExpr fnEnv td env₂ st b with
  | error _ => rfl
  | ok p1 =>
    rcases p1 with ⟨iv1, st1⟩
    dsimp only
    rw [evalOptIntExpr_env_congr_mentions fnEnv td st1 ds (fun v hv => h v (by
      cases str? <;> simp [dimExprMentionsVar] at hv ⊢; exact Or.inl (Or.inr hv)))]
    cases evalOptIntExpr fnEnv td env₂ st1 str? ds with
    | error _ => rfl
    | ok p2 =>
      rcases p2 with ⟨sv2, st2⟩
      dsimp only
      rw [evalOptIntExpr_env_congr_mentions fnEnv td st2 df (fun v hv => h v (by
        cases fl? <;> simp [dimExprMentionsVar] at hv ⊢; exact Or.inr hv))]

theorem evalDimExprs_env_congr_mentions (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {dims : List DimExpr} {env₁ env₂ : Env} (st : RuntimeState) (ds df : Int)
    (h : ∀ v, dims.any (dimExprMentionsVar v) = true → env₁ v = env₂ v) :
    evalDimExprs fnEnv td env₁ st dims ds df = evalDimExprs fnEnv td env₂ st dims ds df := by
  unfold evalDimExprs
  suffices ∀ (xs : List DimExpr) (acc : List DimVal) (s : RuntimeState),
      (∀ v, xs.any (dimExprMentionsVar v) = true → env₁ v = env₂ v) →
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env₁ s d ds df; .ok (acc ++ [dv], s')) (acc, s) =
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env₂ s d ds df; .ok (acc ++ [dv], s')) (acc, s) from
    this dims [] st h
  intro xs; induction xs with
  | nil => intro _ _ _; rfl
  | cons d rest ih =>
    intro acc s hD
    simp only [List.foldlM_cons, bind, Except.bind]
    rw [evalDimExpr_env_congr_mentions fnEnv td s ds df (fun v hv => hD v (by simp [hv]))]
    cases evalDimExpr fnEnv td env₂ s d ds df with
    | error _ => rfl
    | ok p => exact ih _ _ (fun v hv => hD v (by simp [hv]))

theorem lookupBuffers_env_congr {env₁ env₂ : Env} :
    ∀ {syms : List Var},
      (∀ v, syms.any (· == v) = true → env₁ v = env₂ v) →
      lookupBuffers env₁ syms = lookupBuffers env₂ syms
  | [], _ => rfl
  | w :: rest, h => by
    unfold lookupBuffers
    simp only [List.mapM_cons, bind, Except.bind]
    have hw : env₁.lookupBuf w = env₂.lookupBuf w := by
      unfold Env.lookupBuf; rw [h w (by simp)]
    rw [hw]
    cases env₂.lookupBuf w with
    | none => rfl
    | some b =>
      have hRest := lookupBuffers_env_congr (syms := rest) (fun v hv => h v (by simp [hv]))
      unfold lookupBuffers at hRest
      rw [hRest]

theorem evalLetExprBindings_env_congr_full (fnEnv : PureExprEnv) (td : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (env₁ env₂ : Env) (st st' : RuntimeState) (env₁' : Env),
      (∀ v, exprMentionsVarLets v lets = true → env₁ v = env₂ v) →
      evalLetExprBindings fnEnv td env₁ st lets = .ok (env₁', st') →
      ∃ env₂',
        evalLetExprBindings fnEnv td env₂ st lets = .ok (env₂', st') ∧
        (∀ v, (lets.any (fun p => p.1 == v) = true ∨ env₁ v = env₂ v) → env₁' v = env₂' v)
  | [], env₁, env₂, st, st', env₁', _, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    refine ⟨env₂, by simp [evalLetExprBindings], fun v hv => ?_⟩
    rcases hv with hB | hEq
    · simp at hB
    · exact hEq
  | (w, e) :: rest, env₁, env₂, st, st', env₁', hAg, h => by
    simp only [evalLetExprBindings, bind, Except.bind] at h ⊢
    rw [evalExpr_env_congr_mentions fnEnv td e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarLets, hv]))] at h
    cases he : evalExpr fnEnv td env₂ st e with
    | error _ => simp [he] at h
    | ok p =>
      rcases p with ⟨val, st₁⟩
      simp only [he] at h ⊢
      have hRestAg : ∀ v, exprMentionsVarLets v rest = true →
          (env₁.set w val) v = (env₂.set w val) v := by
        intro v hv
        by_cases hvw : v = w
        · subst hvw; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]
          exact hAg v (by simp [exprMentionsVarLets, hv])
      obtain ⟨env₂', hEv2, hEq2⟩ := evalLetExprBindings_env_congr_full fnEnv td rest
        (env₁.set w val) (env₂.set w val) st₁ st' env₁' hRestAg h
      refine ⟨env₂', hEv2, fun v hv => hEq2 v ?_⟩
      simp only [List.any_cons, Bool.or_eq_true, beq_iff_eq] at hv
      rcases hv with (rfl | hInRest) | hEq
      · exact Or.inr (by simp [Env.set_same])
      · exact Or.inl hInRest
      · by_cases hvw : v = w
        · subst hvw; exact Or.inr (by simp [Env.set_same])
        · exact Or.inr (by rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hEq)

/- Mutual environment congruence for `EvalStmt` (pure-sequential `.ok` evaluations). -/
mutual

theorem evalStmt_env_congr_mentions {rtEnv : RuntimeOpEnv} :
    ∀ {s : Stmt} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtIsPureSeq s = true →
      (∀ v, stmtMentionsVar v s = true → env₁ v = env₂ v) →
      EvalStmt rtEnv env₁ st s (.ok st') →
      EvalStmt rtEnv env₂ st s (.ok st')
  | .nop, _, env₂, _, _, _, _, hEv => by cases hEv; exact .nop env₂ _
  | .callStmt opId ins outs scalars attrs, env₁, env₂, st, _, _, hAg, hEv => by
    cases hEv with
    | call_ok hIn hOut hSc hOp hCb =>
      have hIn2 := lookupBuffers_env_congr (env₁ := env₁) (env₂ := env₂) (syms := ins)
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      have hOut2 := lookupBuffers_env_congr (env₁ := env₁) (env₂ := env₂) (syms := outs)
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      have hSc2 := evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars env₁ env₂ st
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      rw [hIn2] at hIn; rw [hOut2] at hOut; rw [hSc2] at hSc
      exact .call_ok hIn hOut hSc hOp hCb
  | .copyStmt _ src srcX dst dstX pad?, env₁, env₂, _, _, _, hAg, hEv => by
    cases hEv with
    | copy_ok hS hD hPad hExec =>
      rename_i srcBuf dstBuf padBuf?
      have hS2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hS ⊢; rw [← hAg src (by rw [stmtMentionsVar_copy]; simp)]; exact hS
      have hD2 : env₂.lookupBuf dst = some dstBuf := by
        unfold Env.lookupBuf at hD ⊢; rw [← hAg dst (by rw [stmtMentionsVar_copy]; simp)]; exact hD
      rw [execCopyStmt_env_congr rtEnv.exprFns (fun _ => true) _ _ srcX _ dstX _
        (fun v hv => hAg v (by rw [stmtMentionsVar_copy]; simp [hv]))] at hExec
      refine .copy_ok hS2 hD2 ?_ hExec
      cases pad? with
      | none => exact hPad
      | some pv =>
        rcases hPad with ⟨pb, hpb, hEq⟩
        refine ⟨pb, ?_, hEq⟩
        unfold Env.lookupBuf at hpb ⊢; rw [← hAg pv (by rw [stmtMentionsVar_copy]; simp)]; exact hpb
  | .letStmt lets body isCl isCo maxS, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | let_stmt hLets hBody =>
      obtain ⟨env₂', hLets2, hEq2⟩ := evalLetExprBindings_env_congr_full rtEnv.exprFns (fun _ => true)
        lets env₁ env₂ _ _ _ (fun v hv => hAg v (by
          rw [stmtMentionsVar_let]; simp [exprMentionsVarLets_imp_any v lets hv])) hLets
      refine .let_stmt hLets2 (evalStmt_env_congr_mentions hP.2 (fun v hv => ?_) hBody)
      unfold applyLetEnv
      cases isCl with
      | false =>
        exact hEq2 v (Or.inr (hAg v (by rw [stmtMentionsVar_let]; simp [hv])))
      | true =>
        unfold Env.restrict
        by_cases hMem : v ∈ lets.map Prod.fst
        · simp only [hMem, ↓reduceIte]
          have hB : lets.any (fun p => p.1 == v) = true := by
            rw [List.any_eq_true]; rw [List.mem_map] at hMem; rcases hMem with ⟨p, hp, hpv⟩
            exact ⟨p, hp, by rw [hpv]; exact beq_self_eq_true _⟩
          exact hEq2 v (Or.inl hB)
        · simp only [hMem, ↓reduceIte]
  | .block stmts, _, _, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_block] at hP
    cases hEv with
    | block hBs =>
      exact .block (evalStmts_env_congr_mentions hP (fun v hv => hAg v (by rw [stmtMentionsVar_block]; exact hv)) hBs)
  | .loop sym mw bounds step? body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | loop hMw hBnd hStp hIters hLoop =>
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv]))] at hMw
      rw [evalIntervalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv]))] at hBnd
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _ 1
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; cases step? <;> simp at hv ⊢; exact Or.inl (Or.inr hv)))] at hStp
      exact .loop hMw hBnd hStp hIters (evalLoopIters_env_congr_mentions hP.2
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv])) hLoop)
  | .allocate sym storage es dims body, env₁, env₂, _, st', hP, hAg, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    generalize hOut : EvalOutcome.ok st' = out at hEv
    cases hEv with
    | allocate_fail => cases hOut
    | allocate_ok hEs hDims hGe hAll hAlloc hBody =>
      rename_i outB
      cases outB with
      | failed _ _ => cases hOut
      | ok stBody =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst st'
        rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
          (fun v hv => hAg v (by rw [stmtMentionsVar_allocate]; simp [hv]))] at hEs
        rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) _ 1 DimVal.unfolded
          (fun v hv => hAg v (by rw [stmtMentionsVar_allocate]; simp [hv]))] at hDims
        exact .allocate_ok hEs hDims hGe hAll hAlloc (evalStmt_env_congr_mentions hP.2 (fun v hv => by
          by_cases hvs : v = sym
          · subst hvs; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
            exact hAg v (by rw [stmtMentionsVar_allocate]; simp [hv])) hBody)
  | .makeBuffer sym base? es? dims body, env₁, env₂, st, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | makeBuffer_ok hEs hBase hDims hBuild hVal hBody =>
      rename_i st1 st2 st3 esV baseVal? rawDims buf
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) st 0
        (fun v hv => hAg v (by cases es? with | none => cases hv | some _ => rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hEs
      rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) st2 1 DimVal.unfolded
        (fun v hv => hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hDims
      refine .makeBuffer_ok hEs ?_ hDims hBuild hVal (evalStmt_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv])) hBody)
      cases base? with
      | none => exact hBase
      | some be =>
        rcases hBase with ⟨bv, hBv, hEq⟩
        rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be env₁ env₂ st1
          (fun v hv => hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hBv
        exact ⟨bv, hBv, hEq⟩
  | .cloneBuffer sym src body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    cases hEv with
    | cloneBuffer hL hBody =>
      rename_i srcBuf
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cloneBuffer]; simp)]; exact hL
      exact .cloneBuffer hL2 (evalStmt_env_congr_mentions hP (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cloneBuffer]; simp [hv])) hBody)
  | .cropBuffer sym src bounds body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | cropBuffer hL hBnd hBody =>
      rename_i st₁ srcBuf evB
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cropBuffer]; simp)]; exact hL
      rw [evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_cropBuffer]; simp [hv]))] at hBnd
      exact .cropBuffer hL2 hBnd (evalStmt_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cropBuffer]; simp [hv])) hBody)
  | .cropDim sym src dim bounds body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | cropDim hL hIv hBody =>
      rename_i st₁ srcBuf ivV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cropDim]; simp)]; exact hL
      rw [evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_cropDim]; simp [hv]))] at hIv
      exact .cropDim hL2 hIv (evalStmt_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cropDim]; simp [hv])) hBody)
  | .sliceBuffer sym src atCoords body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | sliceBuffer hL hAt hBody =>
      rename_i st₁ srcBuf atV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_sliceBuffer]; simp)]; exact hL
      rw [evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords env₁ env₂ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_sliceBuffer]; simp [hv]))] at hAt
      exact .sliceBuffer hL2 hAt (evalStmt_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_sliceBuffer]; simp [hv])) hBody)
  | .sliceDim sym src dim atCoord body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | sliceDim hL hAt hBody =>
      rename_i st₁ srcBuf atV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_sliceDim]; simp)]; exact hL
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_sliceDim]; simp [hv]))] at hAt
      exact .sliceDim hL2 hAt (evalStmt_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_sliceDim]; simp [hv])) hBody)
  | .transpose sym src perm body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    cases hEv with
    | transpose hL hBody =>
      rename_i srcBuf
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_transpose]; simp)]; exact hL
      exact .transpose hL2 (evalStmt_env_congr_mentions hP (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_transpose]; simp [hv])) hBody)
  | .async _ _ _, _, _, _, _, hP, _, _ => by simp [stmtIsPureSeq] at hP
  | .check cond, env₁, env₂, _, _, _, hAg, hEv => by
    cases hEv with
    | check_pass hC hTr =>
      rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) cond env₁ env₂ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_check]; exact hv))] at hC
      exact .check_pass hC hTr

theorem evalStmts_env_congr_mentions {rtEnv : RuntimeOpEnv} :
    ∀ {ss : List Stmt} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtListIsPureSeq ss = true →
      (∀ v, stmtListMentionsVar v ss = true → env₁ v = env₂ v) →
      EvalStmts rtEnv env₁ st ss (.ok st') →
      EvalStmts rtEnv env₂ st ss (.ok st')
  | [], _, env₂, _, _, _, _, hEv => by cases hEv; exact .nil env₂ _
  | s :: rest, _, _, _, _, hP, hAg, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with
    | cons_ok h1 h2 =>
      exact .cons_ok
        (evalStmt_env_congr_mentions hP.1 (fun v hv => hAg v (by rw [stmtListMentionsVar_cons]; simp [hv])) h1)
        (evalStmts_env_congr_mentions hP.2 (fun v hv => hAg v (by rw [stmtListMentionsVar_cons]; simp [hv])) h2)

theorem evalLoopIters_env_congr_mentions {rtEnv : RuntimeOpEnv} :
    ∀ {sym : Var} {body : Stmt} {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtIsPureSeq body = true →
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalLoopIters rtEnv env₁ st sym body iters (.ok st') →
      EvalLoopIters rtEnv env₂ st sym body iters (.ok st')
  | sym, body, [], _, env₂, _, _, _, _, hEv => by cases hEv; exact .nil env₂ _ sym body
  | sym, body, i :: rest, env₁, env₂, _, _, hP, hAg, hEv => by
    cases hEv with
    | cons_ok h1 h2 =>
      exact .cons_ok
        (evalStmt_env_congr_mentions hP (fun v hv => by
          by_cases hvs : v = sym
          · subst hvs; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]; exact hAg v hv) h1)
        (evalLoopIters_env_congr_mentions hP hAg h2)

end

/- Mutual environment congruence for `EvalStmtValid` (pure-sequential `.ok` evaluations). -/
mutual

theorem evalStmtValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} :
    ∀ {s : Stmt} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtIsPureSeq s = true →
      (∀ v, stmtMentionsVar v s = true → env₁ v = env₂ v) →
      EvalStmtValid opEnv spec rtEnv env₁ st s (.ok st') →
      EvalStmtValid opEnv spec rtEnv env₂ st s (.ok st')
  | .nop, _, env₂, _, _, _, _, hEv => by cases hEv; exact .nop env₂ _
  | .callStmt opId ins outs scalars attrs, env₁, env₂, st, _, _, hAg, hEv => by
    cases hEv with
    | call_ok hIn hOut hSc hOp hCb hVal =>
      have hIn2 := lookupBuffers_env_congr (env₁ := env₁) (env₂ := env₂) (syms := ins)
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      have hOut2 := lookupBuffers_env_congr (env₁ := env₁) (env₂ := env₂) (syms := outs)
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      have hSc2 := evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars env₁ env₂ st
        (fun v hv => hAg v (by rw [stmtMentionsVar_call]; simp [hv]))
      rw [hIn2] at hIn; rw [hOut2] at hOut; rw [hSc2] at hSc
      exact .call_ok hIn hOut hSc hOp hCb hVal
  | .copyStmt _ src srcX dst dstX pad?, env₁, env₂, _, _, _, hAg, hEv => by
    cases hEv with
    | copy_ok hS hD hPad hExec =>
      rename_i srcBuf dstBuf padBuf?
      have hS2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hS ⊢; rw [← hAg src (by rw [stmtMentionsVar_copy]; simp)]; exact hS
      have hD2 : env₂.lookupBuf dst = some dstBuf := by
        unfold Env.lookupBuf at hD ⊢; rw [← hAg dst (by rw [stmtMentionsVar_copy]; simp)]; exact hD
      rw [execCopyStmt_env_congr rtEnv.exprFns (fun _ => true) _ _ srcX _ dstX _
        (fun v hv => hAg v (by rw [stmtMentionsVar_copy]; simp [hv]))] at hExec
      refine .copy_ok hS2 hD2 ?_ hExec
      cases pad? with
      | none => exact hPad
      | some pv =>
        rcases hPad with ⟨pb, hpb, hEq⟩
        refine ⟨pb, ?_, hEq⟩
        unfold Env.lookupBuf at hpb ⊢; rw [← hAg pv (by rw [stmtMentionsVar_copy]; simp)]; exact hpb
  | .letStmt lets body isCl isCo maxS, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | let_stmt hLets hBody =>
      obtain ⟨env₂', hLets2, hEq2⟩ := evalLetExprBindings_env_congr_full rtEnv.exprFns (fun _ => true)
        lets env₁ env₂ _ _ _ (fun v hv => hAg v (by
          rw [stmtMentionsVar_let]; simp [exprMentionsVarLets_imp_any v lets hv])) hLets
      refine .let_stmt hLets2 (evalStmtValid_env_congr_mentions hP.2 (fun v hv => ?_) hBody)
      unfold applyLetEnv
      cases isCl with
      | false =>
        exact hEq2 v (Or.inr (hAg v (by rw [stmtMentionsVar_let]; simp [hv])))
      | true =>
        unfold Env.restrict
        by_cases hMem : v ∈ lets.map Prod.fst
        · simp only [hMem, ↓reduceIte]
          have hB : lets.any (fun p => p.1 == v) = true := by
            rw [List.any_eq_true]; rw [List.mem_map] at hMem; rcases hMem with ⟨p, hp, hpv⟩
            exact ⟨p, hp, by rw [hpv]; exact beq_self_eq_true _⟩
          exact hEq2 v (Or.inl hB)
        · simp only [hMem, ↓reduceIte]
  | .block stmts, _, _, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_block] at hP
    cases hEv with
    | block hBs =>
      exact .block (evalStmtsValid_env_congr_mentions hP (fun v hv => hAg v (by rw [stmtMentionsVar_block]; exact hv)) hBs)
  | .loop sym mw bounds step? body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | loop hMw hBnd hStp hIters hLoop =>
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv]))] at hMw
      rw [evalIntervalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv]))] at hBnd
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _ 1
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; cases step? <;> simp at hv ⊢; exact Or.inl (Or.inr hv)))] at hStp
      exact .loop hMw hBnd hStp hIters (evalLoopItersValid_env_congr_mentions hP.2
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; simp [hv])) hLoop)
  | .allocate sym storage es dims body, env₁, env₂, _, st', hP, hAg, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    generalize hOut : EvalOutcome.ok st' = out at hEv
    cases hEv with
    | allocate_ok hEs hDims hGe hAll hAlloc hBody =>
      rename_i outB
      cases outB with
      | failed _ _ => cases hOut
      | ok stBody =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst st'
        rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
          (fun v hv => hAg v (by rw [stmtMentionsVar_allocate]; simp [hv]))] at hEs
        rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) _ 1 DimVal.unfolded
          (fun v hv => hAg v (by rw [stmtMentionsVar_allocate]; simp [hv]))] at hDims
        exact .allocate_ok hEs hDims hGe hAll hAlloc (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
          by_cases hvs : v = sym
          · subst hvs; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
            exact hAg v (by rw [stmtMentionsVar_allocate]; simp [hv])) hBody)
  | .makeBuffer sym base? es? dims body, env₁, env₂, st, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | makeBuffer_ok hEs hBase hDims hBuild hVal hBody =>
      rename_i st1 st2 st3 esV baseVal? rawDims buf
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) st 0
        (fun v hv => hAg v (by cases es? with | none => cases hv | some _ => rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hEs
      rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) st2 1 DimVal.unfolded
        (fun v hv => hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hDims
      refine .makeBuffer_ok hEs ?_ hDims hBuild hVal (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv])) hBody)
      cases base? with
      | none => exact hBase
      | some be =>
        rcases hBase with ⟨bv, hBv, hEq⟩
        rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be env₁ env₂ st1
          (fun v hv => hAg v (by rw [stmtMentionsVar_makeBuffer]; simp [hv]))] at hBv
        exact ⟨bv, hBv, hEq⟩
  | .cloneBuffer sym src body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    cases hEv with
    | cloneBuffer hL hBody =>
      rename_i srcBuf
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cloneBuffer]; simp)]; exact hL
      exact .cloneBuffer hL2 (evalStmtValid_env_congr_mentions hP (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cloneBuffer]; simp [hv])) hBody)
  | .cropBuffer sym src bounds body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | cropBuffer hL hBnd hBody =>
      rename_i st₁ srcBuf evB
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cropBuffer]; simp)]; exact hL
      rw [evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_cropBuffer]; simp [hv]))] at hBnd
      exact .cropBuffer hL2 hBnd (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cropBuffer]; simp [hv])) hBody)
  | .cropDim sym src dim bounds body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | cropDim hL hIv hBody =>
      rename_i st₁ srcBuf ivV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_cropDim]; simp)]; exact hL
      rw [evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_cropDim]; simp [hv]))] at hIv
      exact .cropDim hL2 hIv (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_cropDim]; simp [hv])) hBody)
  | .sliceBuffer sym src atCoords body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | sliceBuffer hL hAt hBody =>
      rename_i st₁ srcBuf atV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_sliceBuffer]; simp)]; exact hL
      rw [evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords env₁ env₂ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_sliceBuffer]; simp [hv]))] at hAt
      exact .sliceBuffer hL2 hAt (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_sliceBuffer]; simp [hv])) hBody)
  | .sliceDim sym src dim atCoord body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    cases hEv with
    | sliceDim hL hAt hBody =>
      rename_i st₁ srcBuf atV
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_sliceDim]; simp)]; exact hL
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
        (fun v hv => hAg v (by rw [stmtMentionsVar_sliceDim]; simp [hv]))] at hAt
      exact .sliceDim hL2 hAt (evalStmtValid_env_congr_mentions hP.2 (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_sliceDim]; simp [hv])) hBody)
  | .transpose sym src perm body, env₁, env₂, _, _, hP, hAg, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    cases hEv with
    | transpose hL hBody =>
      rename_i srcBuf
      have hL2 : env₂.lookupBuf src = some srcBuf := by
        unfold Env.lookupBuf at hL ⊢; rw [← hAg src (by rw [stmtMentionsVar_transpose]; simp)]; exact hL
      exact .transpose hL2 (evalStmtValid_env_congr_mentions hP (fun v hv => by
        by_cases hvs : v = sym
        · subst hvs; simp [Env.set_same]
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hAg v (by rw [stmtMentionsVar_transpose]; simp [hv])) hBody)
  | .async _ _ _, _, _, _, _, hP, _, _ => by simp [stmtIsPureSeq] at hP
  | .check cond, env₁, env₂, _, _, _, hAg, hEv => by
    cases hEv with
    | check_ok hC hTr =>
      rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) cond env₁ env₂ _
        (fun v hv => hAg v (by rw [stmtMentionsVar_check]; exact hv))] at hC
      exact .check_ok hC hTr

theorem evalStmtsValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} :
    ∀ {ss : List Stmt} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtListIsPureSeq ss = true →
      (∀ v, stmtListMentionsVar v ss = true → env₁ v = env₂ v) →
      EvalStmtsValid opEnv spec rtEnv env₁ st ss (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env₂ st ss (.ok st')
  | [], _, env₂, _, _, _, _, hEv => by cases hEv; exact .nil env₂ _
  | s :: rest, _, _, _, _, hP, hAg, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with
    | cons_ok h1 h2 =>
      exact .cons_ok
        (evalStmtValid_env_congr_mentions hP.1 (fun v hv => hAg v (by rw [stmtListMentionsVar_cons]; simp [hv])) h1)
        (evalStmtsValid_env_congr_mentions hP.2 (fun v hv => hAg v (by rw [stmtListMentionsVar_cons]; simp [hv])) h2)

theorem evalLoopItersValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} :
    ∀ {sym : Var} {body : Stmt} {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState},
      stmtIsPureSeq body = true →
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalLoopItersValid opEnv spec rtEnv env₁ st sym body iters (.ok st') →
      EvalLoopItersValid opEnv spec rtEnv env₂ st sym body iters (.ok st')
  | sym, body, [], _, env₂, _, _, _, _, hEv => by cases hEv; exact .nil env₂ _ sym body
  | sym, body, i :: rest, env₁, env₂, _, _, hP, hAg, hEv => by
    cases hEv with
    | cons_ok h1 h2 =>
      exact .cons_ok
        (evalStmtValid_env_congr_mentions hP (fun v hv => by
          by_cases hvs : v = sym
          · subst hvs; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]; exact hAg v hv) h1)
        (evalLoopItersValid_env_congr_mentions hP hAg h2)

end

/-- Erase all bindings of variables in `vs` from `env`. -/
def eraseVars (vs : List Var) (env : Env) : Env :=
  fun v => if varIn vs v then none else env v

theorem eraseVars_eq_self {vs : List Var} {env : Env} {v : Var} (h : v ∉ vs) :
    eraseVars vs env v = env v := by
  unfold eraseVars; rw [varIn_eq_false.mpr h]; rfl

theorem eraseVars_eq_none {vs : List Var} {env : Env} {v : Var} (h : v ∈ vs) :
    eraseVars vs env v = none := by
  unfold eraseVars; rw [varIn_eq_true.mpr h]; rfl

theorem eraseVars_eq_of_not_mentions {vs : List Var} {env : Env} {s : Stmt}
    (hNM : stmtMentionsAny vs s = false) :
    ∀ v, stmtMentionsVar v s = true → env v = eraseVars vs env v := by
  intro v hv
  have hNotIn : v ∉ vs := by
    intro hMem
    unfold stmtMentionsAny at hNM
    have hT : vs.any (fun w => stmtMentionsVar w s) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
    rw [hT] at hNM; cases hNM
  exact (eraseVars_eq_self hNotIn).symm

theorem eraseVars_eq_of_not_mentions_list {vs : List Var} {env : Env} {ss : List Stmt}
    (hNM : stmtListMentionsAny vs ss = false) :
    ∀ v, stmtListMentionsVar v ss = true → env v = eraseVars vs env v := by
  intro v hv
  have hNotIn : v ∉ vs := by
    intro hMem
    unfold stmtListMentionsAny at hNM
    have hT : vs.any (fun w => stmtListMentionsVar w ss) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
    rw [hT] at hNM; cases hNM
  exact (eraseVars_eq_self hNotIn).symm

mutual

theorem stmtNoMaskEscape_nil_of_pureSeq :
    ∀ (s : Stmt), stmtIsPureSeq s = true → stmtNoMaskEscape [] s = true
  | .nop, _ | .callStmt _ _ _ _ _, _ | .copyStmt _ _ _ _ _ _, _ | .check _, _ => rfl
  | .letStmt lets body isCl isCo maxS, hP => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_let]
    have hE : exprLetsMentionsAny [] lets = false := rfl
    have hF : (if isCl then ([] : List Var) else [].filter (fun v => !lets.any (fun p => p.1 == v))) = [] := by
      cases isCl <;> rfl
    rw [hE, hF]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .block stmts, hP => by
    rw [stmtIsPureSeq_block] at hP; rw [stmtNoMaskEscape_block]
    exact stmtListNoMaskEscape_nil_of_pureSeq stmts hP
  | .loop _ _ _ _ body, hP => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_loop]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .allocate _ _ _ _ body, hP => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_allocate]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .makeBuffer _ base? _ _ body, hP => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_makeBuffer]
    have hO : optExprMentionsAny [] base? = false := by cases base? <;> rfl
    rw [hO]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .cloneBuffer _ _ body, hP => by
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [stmtNoMaskEscape_cloneBuffer]
    exact stmtNoMaskEscape_nil_of_pureSeq body hP
  | .cropBuffer _ _ _ body, hP => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropBuffer]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .cropDim _ _ _ _ body, hP => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropDim]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .sliceBuffer _ _ _ body, hP => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceBuffer]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .sliceDim _ _ _ _ body, hP => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceDim]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .transpose _ _ _ body, hP => by
    rw [stmtIsPureSeq_transpose] at hP; rw [stmtNoMaskEscape_transpose]
    exact stmtNoMaskEscape_nil_of_pureSeq body hP
  | .async _ _ _, hP => by simp [stmtIsPureSeq] at hP

theorem stmtListNoMaskEscape_nil_of_pureSeq :
    ∀ (ss : List Stmt), stmtListIsPureSeq ss = true → stmtListNoMaskEscape [] ss = true
  | [], _ => rfl
  | s :: rest, hP => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    simp only [stmtListNoMaskEscape, Bool.and_eq_true]
    exact ⟨stmtNoMaskEscape_nil_of_pureSeq s hP.1, stmtListNoMaskEscape_nil_of_pureSeq rest hP.2⟩

end

/-! #### 4.2 `.clone` / `.crop` Compatibility Lemmas -/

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

theorem cropBuffer_of_subbox {b : BufferVal} {rawDimsB : List DimVal}
    (hLen : b.dims.length = rawDimsB.length)
    (hSub : ∀ (i : Nat) (dA dB : DimVal),
      b.dims[i]? = some dA → rawDimsB[i]? = some dB →
      dA.stride = dB.stride ∧ dA.foldFactor = dB.foldFactor ∧
      dA.min ≤ dB.min ∧ dB.min ≤ dB.max ∧ dB.max ≤ dA.max) :
    b.cropBuffer (rawDimsB.map fun d => (some d.min, some d.max)) =
      { b with dims := rawDimsB } := by
  unfold BufferVal.cropBuffer
  have hAux : ∀ (k : Nat) (cur : BufferVal) (ds : List DimVal),
      cur.backing = b.backing →
      cur.elemSize = b.elemSize →
      cur.coordMap = b.coordMap →
      cur.dims.length = b.dims.length →
      k + ds.length = rawDimsB.length →
      (∀ i < k, cur.dims[i]? = rawDimsB[i]?) →
      (∀ i, k ≤ i → cur.dims[i]? = b.dims[i]?) →
      (∀ j, j < ds.length → ds[j]? = rawDimsB[k + j]?) →
      ((ds.map fun d => (some d.min, some d.max)).zipIdx k).foldl
        (fun cur ((lo?, hi?), d) =>
          if lo?.isSome || hi?.isSome then
            let old := cur.dim d
            cur.cropDim d (lo?.getD old.min) (hi?.getD old.max)
          else cur) cur = { b with dims := rawDimsB } := by
    intro k cur ds
    induction ds generalizing k cur with
    | nil =>
      intro hBk hEs hCm hCL hKL hPre _ _
      simp only [List.length_nil, Nat.add_zero] at hKL
      simp only [List.map_nil, List.zipIdx_nil, List.foldl_nil]
      cases cur with
      | mk bk es dms cm =>
        dsimp only at hBk hEs hCm hCL hPre
        subst hBk; subst hEs; subst hCm
        congr 1
        apply List.ext_getElem?
        intro i
        by_cases hi : i < rawDimsB.length
        · exact hPre i (by omega)
        · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]
    | cons d rest ih =>
      intro hBk hEs hCm hCL hKL hPre hPost hDs
      simp only [List.length_cons] at hKL
      simp only [List.map_cons, List.zipIdx_cons, List.foldl_cons, Option.isSome_some,
        Bool.or_self, ↓reduceIte, Option.getD_some]
      have hkLt : k < cur.dims.length := by omega
      have hdEq : rawDimsB[k]? = some d := by
        have := hDs 0 (by simp); simpa using this.symm
      have haEq : b.dims[k]? = some b.dims[k] := List.getElem?_eq_getElem (by omega)
      have hcurK : cur.dims[k]? = some b.dims[k] := (hPost k (Nat.le_refl k)).trans haEq
      have hcurK' : cur.dims[k] = b.dims[k] := Option.some.inj ((List.getElem?_eq_getElem hkLt).symm.trans hcurK)
      obtain ⟨hStr, hFld, hMin, hMid, hMax⟩ := hSub k b.dims[k] d haEq hdEq
      have hStepEq : cur.cropDim k d.min d.max = { cur with dims := cur.dims.set k d } := by
        unfold BufferVal.cropDim
        simp only [hkLt, ↓reduceDIte, hcurK']
        have hMinEq : max d.min b.dims[k].min = d.min := by omega
        have hMaxEq : min d.max b.dims[k].max = d.max := by omega
        have hNotEmp : ¬ (d.max < d.min) := by omega
        have hDimEq : DimVal.mk d.min d.max b.dims[k].stride b.dims[k].foldFactor = d := by
          cases d; simp_all
        simp only [hMinEq, hMaxEq, hNotEmp, ↓reduceIte]
        rw [hDimEq]
      rw [hStepEq]
      apply ih (k + 1) { cur with dims := cur.dims.set k d } hBk hEs hCm (by simp [hCL]) (by omega)
      · intro i hi
        by_cases hik : i = k
        · subst hik; rw [List.getElem?_set_self hkLt, hdEq]
        · rw [List.getElem?_set_ne (Ne.symm hik)]; exact hPre i (by omega)
      · intro i hi
        rw [List.getElem?_set_ne (by omega)]; exact hPost i (by omega)
      · intro j hj
        have := hDs (j + 1) (by simp; omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 j] using this
  exact hAux 0 b rawDimsB rfl rfl rfl rfl (by omega) (fun _ hi => by omega) (fun _ _ => rfl)
    (fun j hj => by rw [Nat.zero_add])

theorem evalOptIntervalList_of_evalDimExprs_crop (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    ∀ {dimsB : List DimExpr} {rawDimsB : List DimVal},
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
        dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      evalDimExprs fnEnv td env st dimsB 1 DimVal.unfolded = .ok (rawDimsB, st) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      evalOptIntervalList fnEnv td env st (dimsB.map (·.bounds)) =
        .ok (rawDimsB.map (fun d => (some d.min, some d.max)), st) ∧
      (∀ d ∈ rawDimsB, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded) := by
  unfold evalDimExprs evalOptIntervalList
  suffices ∀ (dimsB : List DimExpr) (accD : List DimVal) (rawDimsB : List DimVal),
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
        dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      dimsB.foldlM (fun (acc, s) d => do
        let (dv, s') ← evalDimExpr fnEnv td env s d 1 DimVal.unfolded
        .ok (acc ++ [dv], s')) (accD, st) = .ok (rawDimsB, st) →
      (dimsB.map (·.bounds)).foldlM (fun (acc, s) iv => do
        let (pair, s') ← evalOptIntervalExpr fnEnv td env s iv
        .ok (acc ++ [pair], s')) (accD.map (fun d => (some d.min, some d.max)), st) =
        .ok (rawDimsB.map (fun d => (some d.min, some d.max)), st) ∧
      (∀ d ∈ rawDimsB, d ∈ accD ∨ (d.stride = 1 ∧ d.foldFactor = DimVal.unfolded)) by
    intro dimsB rawDimsB hSh hEv hP
    obtain ⟨h1, h2⟩ := this dimsB [] rawDimsB hSh hP hEv
    exact ⟨h1, fun d hd => (h2 d hd).elim (fun hc => by cases hc) id⟩
  intro dimsB
  induction dimsB with
  | nil =>
    intro accD rawDimsB _ _ hEv
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩
    exact ⟨rfl, fun _ hd => Or.inl hd⟩
  | cons dB rest ih =>
    intro accD rawDimsB hSh hP hEv
    have hSh0 := hSh dB List.mem_cons_self
    have hP0 := hP dB List.mem_cons_self
    rcases dB with ⟨⟨min?, max?⟩, str?, fl?⟩
    dsimp only at hSh0
    cases str? with
    | some _ => simp at hSh0
    | none =>
      cases fl? with
      | some _ => simp at hSh0
      | none =>
        cases min? with
        | none => simp at hSh0
        | some loE =>
          cases max? with
          | none => simp at hSh0
          | some hiE =>
            simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hP0
            simp only [List.foldlM_cons, bind, Except.bind] at hEv
            cases hDim : evalDimExpr fnEnv td env st ⟨⟨some loE, some hiE⟩, none, none⟩ 1 DimVal.unfolded with
            | error _ => rw [hDim] at hEv; cases hEv
            | ok pDim =>
              rcases pDim with ⟨dv0, st0⟩
              rw [hDim] at hEv; dsimp only at hEv
              unfold evalDimExpr evalIntervalExpr evalOptIntExpr at hDim
              simp only [bind, Except.bind] at hDim
              cases hLo : evalIntExpr fnEnv td env st loE with
              | error _ => rw [hLo] at hDim; cases hDim
              | ok pLo =>
                rcases pLo with ⟨vLo, st1⟩
                rw [hLo] at hDim
                have hS1 : st1 = st := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.1).mp hLo).2
                subst st1; dsimp only at hDim
                cases hHi : evalIntExpr fnEnv td env st hiE with
                | error _ => rw [hHi] at hDim; cases hDim
                | ok pHi =>
                  rcases pHi with ⟨vHi, st2⟩
                  rw [hHi] at hDim
                  have hS2 : st2 = st := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.2).mp hHi).2
                  subst st2; dsimp only at hDim
                  simp only [Except.ok.injEq, Prod.mk.injEq] at hDim
                  rcases hDim with ⟨hDv0, hSt0⟩
                  subst dv0; subst st0
                  simp only [List.map_cons, List.foldlM_cons, bind, Except.bind, evalOptIntervalExpr,
                    hLo, hHi]
                  have hMapApp : accD.map (fun d => (some d.min, some d.max)) ++ [(some vLo, some vHi)] =
                      (accD ++ [DimVal.mk vLo vHi 1 DimVal.unfolded]).map (fun d => (some d.min, some d.max)) := by
                    simp
                  rw [hMapApp]
                  obtain ⟨hR1, hR2⟩ := ih (accD ++ [DimVal.mk vLo vHi 1 DimVal.unfolded]) rawDimsB
                    (fun x hx => hSh x (List.mem_cons_of_mem _ hx))
                    (fun x hx => hP x (List.mem_cons_of_mem _ hx)) hEv
                  refine ⟨hR1, fun d hd => ?_⟩
                  rcases hR2 d hd with hIn | hNew
                  · rw [List.mem_append, List.mem_singleton] at hIn
                    rcases hIn with hOld | rfl
                    · exact Or.inl hOld
                    · exact Or.inr ⟨rfl, rfl⟩
                  · exact Or.inr hNew

theorem evalDimExprs_of_evalOptIntervalList_crop (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    ∀ {dimsB : List DimExpr} {evBnds : List (Option Int × Option Int)},
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
        dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      evalOptIntervalList fnEnv td env st (dimsB.map (·.bounds)) = .ok (evBnds, st) →
      ∃ rawDimsB : List DimVal,
        evalDimExprs fnEnv td env st dimsB 1 DimVal.unfolded = .ok (rawDimsB, st) ∧
        evBnds = rawDimsB.map (fun d => (some d.min, some d.max)) ∧
        (∀ d ∈ rawDimsB, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded) := by
  unfold evalDimExprs evalOptIntervalList
  suffices ∀ (dimsB : List DimExpr) (accD : List DimVal) (evBnds : List (Option Int × Option Int)),
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
        dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      (dimsB.map (·.bounds)).foldlM (fun (acc, s) iv => do
        let (pair, s') ← evalOptIntervalExpr fnEnv td env s iv
        .ok (acc ++ [pair], s')) (accD.map (fun d => (some d.min, some d.max)), st) = .ok (evBnds, st) →
      ∃ rawDimsB : List DimVal,
        dimsB.foldlM (fun (acc, s) d => do
          let (dv, s') ← evalDimExpr fnEnv td env s d 1 DimVal.unfolded
          .ok (acc ++ [dv], s')) (accD, st) = .ok (rawDimsB, st) ∧
        evBnds = rawDimsB.map (fun d => (some d.min, some d.max)) ∧
        (∀ d ∈ rawDimsB, d ∈ accD ∨ (d.stride = 1 ∧ d.foldFactor = DimVal.unfolded)) by
    intro dimsB evBnds hSh hP hEv
    obtain ⟨rawDimsB, h1, h2, h3⟩ := this dimsB [] evBnds hSh hP hEv
    exact ⟨rawDimsB, h1, h2, fun d hd => (h3 d hd).elim (fun hc => by cases hc) id⟩
  intro dimsB
  induction dimsB with
  | nil =>
    intro accD evBnds _ _ hEv
    simp only [List.map_nil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩
    exact ⟨accD, rfl, rfl, fun _ hd => Or.inl hd⟩
  | cons dB rest ih =>
    intro accD evBnds hSh hP hEv
    have hSh0 := hSh dB List.mem_cons_self
    have hP0 := hP dB List.mem_cons_self
    rcases dB with ⟨⟨min?, max?⟩, str?, fl?⟩
    dsimp only at hSh0
    cases str? with
    | some _ => simp at hSh0
    | none =>
      cases fl? with
      | some _ => simp at hSh0
      | none =>
        cases min? with
        | none => simp at hSh0
        | some loE =>
          cases max? with
          | none => simp at hSh0
          | some hiE =>
            simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hP0
            simp only [List.map_cons, List.foldlM_cons, bind, Except.bind] at hEv
            cases hIv : evalOptIntervalExpr fnEnv td env st ⟨some loE, some hiE⟩ with
            | error _ => rw [hIv] at hEv; cases hEv
            | ok pIv =>
              rcases pIv with ⟨pair0, st0⟩
              rw [hIv] at hEv; dsimp only at hEv
              unfold evalOptIntervalExpr at hIv
              simp only [bind, Except.bind] at hIv
              cases hLo : evalIntExpr fnEnv td env st loE with
              | error _ => rw [hLo] at hIv; cases hIv
              | ok pLo =>
                rcases pLo with ⟨vLo, st1⟩
                rw [hLo] at hIv
                have hS1 : st1 = st := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.1).mp hLo).2
                subst st1; dsimp only at hIv
                cases hHi : evalIntExpr fnEnv td env st hiE with
                | error _ => rw [hHi] at hIv; cases hIv
                | ok pHi =>
                  rcases pHi with ⟨vHi, st2⟩
                  rw [hHi] at hIv
                  have hS2 : st2 = st := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.2).mp hHi).2
                  subst st2; dsimp only at hIv
                  simp only [Except.ok.injEq, Prod.mk.injEq] at hIv
                  rcases hIv with ⟨hPair0, hSt0⟩
                  subst pair0; subst st0
                  have hMapApp : accD.map (fun d => (some d.min, some d.max)) ++ [(some vLo, some vHi)] =
                      (accD ++ [DimVal.mk vLo vHi 1 DimVal.unfolded]).map (fun d => (some d.min, some d.max)) := by
                    simp
                  rw [hMapApp] at hEv
                  obtain ⟨rawDimsB, hR1, hR2, hR3⟩ := ih (accD ++ [DimVal.mk vLo vHi 1 DimVal.unfolded]) evBnds
                    (fun x hx => hSh x (List.mem_cons_of_mem _ hx))
                    (fun x hx => hP x (List.mem_cons_of_mem _ hx)) hEv
                  refine ⟨rawDimsB, ?_, hR2, fun d hd => ?_⟩
                  · simp only [List.foldlM_cons, bind, Except.bind, evalDimExpr, evalIntervalExpr,
                      evalOptIntExpr, hLo, hHi]
                    exact hR1
                  · rcases hR3 d hd with hIn | hNew
                    · rw [List.mem_append, List.mem_singleton] at hIn
                      rcases hIn with hOld | rfl
                      · exact Or.inl hOld
                      · exact Or.inr ⟨rfl, rfl⟩
                    · exact Or.inr hNew

theorem evalDimExprs_getElem? (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    ∀ {dims : List DimExpr} {vals : List DimVal},
      (∀ d ∈ dims, isPureDimExpr d = true) →
      evalDimExprs fnEnv td env st dims 1 DimVal.unfolded = .ok (vals, st) →
      vals.length = dims.length ∧
      ∀ (i : Nat) (de : DimExpr) (dv : DimVal),
        dims[i]? = some de → vals[i]? = some dv →
        evalDimExpr fnEnv td env st de 1 DimVal.unfolded = .ok (dv, st) := by
  unfold evalDimExprs
  suffices ∀ (dims : List DimExpr) (acc vals : List DimVal),
      (∀ d ∈ dims, isPureDimExpr d = true) →
      dims.foldlM (fun (acc, s) d => do
        let (dv, s') ← evalDimExpr fnEnv td env s d 1 DimVal.unfolded
        .ok (acc ++ [dv], s')) (acc, st) = .ok (vals, st) →
      vals.length = acc.length + dims.length ∧
      (∀ i < acc.length, vals[i]? = acc[i]?) ∧
      (∀ (i : Nat) (de : DimExpr) (dv : DimVal),
        dims[i]? = some de → vals[acc.length + i]? = some dv →
        evalDimExpr fnEnv td env st de 1 DimVal.unfolded = .ok (dv, st)) by
    intro dims vals hP hEv
    obtain ⟨hL, _, hG⟩ := this dims [] vals hP hEv
    exact ⟨by simpa using hL, fun i de dv h1 h2 => hG i de dv h1 (by simpa using h2)⟩
  intro dims
  induction dims with
  | nil =>
    intro acc vals _ hEv
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩
    exact ⟨by simp, fun _ _ => rfl, fun _ _ _ h => by simp at h⟩
  | cons d rest ih =>
    intro acc vals hP hEv
    have hP0 := hP d List.mem_cons_self
    simp only [List.foldlM_cons, bind, Except.bind] at hEv
    cases hdEv : evalDimExpr fnEnv td env st d 1 DimVal.unfolded with
    | error _ => rw [hdEv] at hEv; cases hEv
    | ok p =>
      rcases p with ⟨dv0, st1⟩
      rw [hdEv] at hEv
      have hSt1 : st1 = st := by
        rcases d with ⟨⟨min?, max?⟩, str?, fl?⟩
        simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hP0
        unfold evalDimExpr evalIntervalExpr at hdEv
        cases min? <;> cases max? <;> simp [bind, Except.bind] at hdEv
        rename_i loE hiE
        cases h1 : evalIntExpr fnEnv td env st loE with
        | error _ => rw [h1] at hdEv; cases hdEv
        | ok p1 =>
          rcases p1 with ⟨v1, s1⟩
          rw [h1] at hdEv
          have hs1 := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.1).mp h1).2; subst s1
          dsimp only at hdEv
          cases h2 : evalIntExpr fnEnv td env st hiE with
          | error _ => rw [h2] at hdEv; cases hdEv
          | ok p2 =>
            rcases p2 with ⟨v2, s2⟩
            rw [h2] at hdEv
            have hs2 := ((evalIntExpr_ok_iff_evalPureInt_ok hP0.1.1.2).mp h2).2; subst s2
            dsimp only at hdEv
            have hs3 : ∀ e? defV (v : Int) s', isPureOptExpr e? = true →
                evalOptIntExpr fnEnv td env st e? defV = .ok (v, s') → s' = st := by
              intro e? defV v s' hp he
              cases e? with
              | none => simp [evalOptIntExpr] at he; exact he.2.symm
              | some e => exact ((evalIntExpr_ok_iff_evalPureInt_ok hp).mp he).2
            cases h3 : evalOptIntExpr fnEnv td env st str? 1 with
            | error _ => rw [h3] at hdEv; cases hdEv
            | ok p3 =>
              rcases p3 with ⟨v3, s3⟩
              rw [h3] at hdEv; have hs3' := hs3 str? 1 v3 s3 hP0.1.2 h3; subst s3
              dsimp only at hdEv
              cases h4 : evalOptIntExpr fnEnv td env st fl? DimVal.unfolded with
              | error _ => rw [h4] at hdEv; cases hdEv
              | ok p4 =>
                rcases p4 with ⟨v4, s4⟩
                rw [h4] at hdEv; dsimp only at hdEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hdEv
                rw [← hdEv.2]; exact hs3 fl? DimVal.unfolded v4 s4 hP0.2 h4
      subst st1
      dsimp only at hEv
      obtain ⟨hLen, hPre, hGet⟩ := ih (acc ++ [dv0]) vals (fun x hx => hP x (List.mem_cons_of_mem _ hx)) hEv
      refine ⟨by simp at hLen ⊢; omega, ?_, ?_⟩
      · intro i hi
        have := hPre i (by simp; omega)
        rw [List.getElem?_append_left hi] at this; exact this
      · intro i de dv hde hdv
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hde; subst hde
          have h0 := hPre acc.length (by simp)
          rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero] at h0
          rw [Nat.add_zero] at hdv
          have hEq : dv = dv0 := Option.some.inj (hdv.symm.trans h0)
          subst hEq; exact hdEv
        | succ i' =>
          simp only [List.getElem?_cons_succ] at hde
          have hIdx : (acc ++ [dv0]).length + i' = acc.length + (i' + 1) := by simp; omega
          exact hGet i' de dv hde (by rw [hIdx]; exact hdv)

theorem checkDimCropCompat_eval {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dA dB : DimExpr} {vA vB : DimVal}
    (hPA : isPureDimExpr dA = true) (hPB : isPureDimExpr dB = true)
    (hC : checkDimCropCompat dA dB = true)
    (hEvA : evalDimExpr fnEnv td env st dA 1 DimVal.unfolded = .ok (vA, st))
    (hEvB : evalDimExpr fnEnv td env st dB 1 DimVal.unfolded = .ok (vB, st)) :
    vA.stride = 1 ∧ vA.foldFactor = DimVal.unfolded ∧
    vB.stride = 1 ∧ vB.foldFactor = DimVal.unfolded ∧
    vA.min ≤ vB.min ∧ vB.min ≤ vB.max ∧ vB.max ≤ vA.max := by
  rcases dA with ⟨⟨minA?, maxA?⟩, strA?, flA?⟩
  rcases dB with ⟨⟨minB?, maxB?⟩, strB?, flB?⟩
  unfold checkDimCropCompat at hC
  cases strA? <;> [skip; simp at hC]
  cases flA? <;> [skip; simp at hC]
  cases strB? <;> [skip; simp at hC]
  cases flB? <;> [skip; simp at hC]
  cases minA? <;> [simp at hC; skip]
  cases maxA? <;> [simp at hC; skip]
  cases minB? <;> [simp at hC; skip]
  cases maxB? <;> [simp at hC; skip]
  rename_i loA hiA loB hiB
  simp only [Option.isNone_none, Bool.true_and, Bool.and_eq_true] at hC
  simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hPA hPB
  unfold evalDimExpr evalIntervalExpr evalOptIntExpr at hEvA hEvB
  simp only [bind, Except.bind] at hEvA hEvB
  cases h1 : evalIntExpr fnEnv td env st loA with
  | error _ => rw [h1] at hEvA; cases hEvA
  | ok p1 =>
    rcases p1 with ⟨v1, s1⟩
    rw [h1] at hEvA
    have hs1 := ((evalIntExpr_ok_iff_evalPureInt_ok hPA.1.1.1).mp h1).2; subst s1
    dsimp only at hEvA
    cases h2 : evalIntExpr fnEnv td env st hiA with
    | error _ => rw [h2] at hEvA; cases hEvA
    | ok p2 =>
      rcases p2 with ⟨v2, s2⟩
      rw [h2] at hEvA
      have hs2 := ((evalIntExpr_ok_iff_evalPureInt_ok hPA.1.1.2).mp h2).2; subst s2
      dsimp only at hEvA; simp only [Except.ok.injEq, Prod.mk.injEq] at hEvA
      cases h3 : evalIntExpr fnEnv td env st loB with
      | error _ => rw [h3] at hEvB; cases hEvB
      | ok p3 =>
        rcases p3 with ⟨v3, s3⟩
        rw [h3] at hEvB
        have hs3 := ((evalIntExpr_ok_iff_evalPureInt_ok hPB.1.1.1).mp h3).2; subst s3
        dsimp only at hEvB
        cases h4 : evalIntExpr fnEnv td env st hiB with
        | error _ => rw [h4] at hEvB; cases hEvB
        | ok p4 =>
          rcases p4 with ⟨v4, s4⟩
          rw [h4] at hEvB
          have hs4 := ((evalIntExpr_ok_iff_evalPureInt_ok hPB.1.1.2).mp h4).2; subst s4
          dsimp only at hEvB; simp only [Except.ok.injEq, Prod.mk.injEq] at hEvB
          have hp1 := ((evalIntExpr_ok_iff_evalPureInt_ok hPA.1.1.1).mp h1).1
          have hp2 := ((evalIntExpr_ok_iff_evalPureInt_ok hPA.1.1.2).mp h2).1
          have hp3 := ((evalIntExpr_ok_iff_evalPureInt_ok hPB.1.1.1).mp h3).1
          have hp4 := ((evalIntExpr_ok_iff_evalPureInt_ok hPB.1.1.2).mp h4).1
          have hLe1 := proveLe_sound hPA.1.1.1 hPB.1.1.1 hC.1.1 hp1 hp3
          have hLe2 := proveLe_sound hPB.1.1.2 hPA.1.1.2 hC.1.2 hp4 hp2
          have hLe3 := proveLe_sound hPB.1.1.1 hPB.1.1.2 hC.2 hp3 hp4
          rcases hEvA with ⟨hVA, _⟩; rcases hEvB with ⟨hVB, _⟩
          subst vA; subst vB
          exact ⟨rfl, rfl, rfl, rfl, hLe1, hLe3, hLe2⟩

/-! #### 4.3 Phase-1 Invariant & Target Block (`checkStmtsForInPlace`) -/

/-- Phase-1 bisimulation invariant inside the rewritten `allocate symB` scope before the
    in-place transition `callStmt` executes. -/
structure Phase1Inv (n₀ : Nat) (idA idAOrig idB : AllocId)
    (bufBOpt bufBOrig : BufferVal)
    (aliasesA aliasesB : List Var)
    (φ : AllocId → Option AllocId)
    (stOpt stOrig : RuntimeState)
    (envOpt envOrig : Env) : Prop where
  st_rel : StateRel n₀ φ (fun _ _ => True) stOpt stOrig
  n0_le_idA : n₀ ≤ idA.id
  n0_le_idB : n₀ ≤ idB.id
  phi_idA : φ idA = some idAOrig
  idB_lt : idB.id < stOrig.heap.allocs.length
  idB_fresh_range : ∀ i1, φ i1 ≠ some idB
  compat_AB : ∃ aA aB, stOpt.heap.get? idA = some aA ∧ stOrig.heap.get? idB = some aB ∧
    aA.alive = true ∧ aB.alive = true ∧ AllocCompat aA aB
  bufB_opt_bk : bufBOpt.backing = .alloc idA
  bufB_orig_bk : bufBOrig.backing = .alloc idB
  bufB_meta : bufBOpt.elemSize = bufBOrig.elemSize ∧
    bufBOpt.dims = bufBOrig.dims ∧ bufBOpt.coordMap = bufBOrig.coordMap
  bufB_range : BufCoordMapInRange bufBOpt
  bufB_nb : ∀ d ∈ bufBOpt.dims, d.stride ≠ 0
  disj_AB : ∀ v, v ∈ aliasesA → v ∉ aliasesB
  aliasesB_eq : ∀ v, v ∈ aliasesB → envOpt v = some (.buf bufBOpt) ∧ envOrig v = some (.buf bufBOrig)
  env_noB_rel : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap
    (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig)
  idA_tracked : ∀ v rv, envOpt v = some rv → ValHasAllocId idA rv → v ∈ aliasesA ∨ v ∈ aliasesB
  idB_absent : ∀ v rv, envOrig v = some rv → ValHasAllocId idB rv → v ∈ aliasesB

theorem phase1Inv_of_before_step {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var}
    {φ φ' : AllocId → Option AllocId}
    {stOpt stOrig stOpt' stOrig' : RuntimeState}
    {envOpt envOrig : Env}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSt' : StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig')
    (hExt : PhiExt stOpt.heap stOrig.heap φ φ')
    (hM1 : HeapMetaPreserved stOpt.heap stOpt'.heap)
    (hM2 : HeapMetaPreserved stOrig.heap stOrig'.heap) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ' stOpt' stOrig' envOpt envOrig where
  st_rel := hSt'
  n0_le_idA := hInv.n0_le_idA
  n0_le_idB := hInv.n0_le_idB
  phi_idA := hExt.1 idA idAOrig hInv.phi_idA
  idB_lt := Nat.lt_of_lt_of_le hInv.idB_lt (heapMetaPreserved_length_le hM2)
  idB_fresh_range := fun i1 hEq => by
    rcases hExt.2 i1 idB hEq with hOld | ⟨_, hGe⟩
    · exact hInv.idB_fresh_range i1 hOld
    · have := hInv.idB_lt; omega
  compat_AB := by
    obtain ⟨aA, aB, hGA, hGB, hAlA, hAlB, hComp⟩ := hInv.compat_AB
    obtain ⟨aA', hGA', hDA, hEA, hSA, hAlA'⟩ := hM1 idA aA hGA
    obtain ⟨aB', hGB', hDB, hEB, hSB, hAlB'⟩ := hM2 idB aB hGB
    refine ⟨aA', aB', hGA', hGB', hAlA'.trans hAlA, hAlB'.trans hAlB, ?_⟩
    exact ⟨by rw [hEA, hEB]; exact hComp.1, by rw [hSA, hSB]; exact hComp.2.1,
      by rw [hAlA', hAlB']; exact hComp.2.2.1, by rw [hDA, hDB]; exact hComp.2.2.2⟩
  bufB_opt_bk := hInv.bufB_opt_bk
  bufB_orig_bk := hInv.bufB_orig_bk
  bufB_meta := hInv.bufB_meta
  bufB_range := hInv.bufB_range
  bufB_nb := hInv.bufB_nb
  disj_AB := hInv.disj_AB
  aliasesB_eq := hInv.aliasesB_eq
  env_noB_rel := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh hExt hM1 hInv.env_noB_rel
  idA_tracked := hInv.idA_tracked
  idB_absent := hInv.idB_absent

theorem buf_isEmpty_false_of_contains {b : BufferVal} {c : Coord}
    (hNb : ∀ d ∈ b.dims, d.stride ≠ 0)
    (hc : b.ContainsCoord c) : b.isEmpty = false := by
  unfold BufferVal.isEmpty
  rw [List.any_eq_false]
  intro d hd
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
  have hCi := hc i b.dims[i] (List.getElem?_eq_getElem hi)
  have hStr := hNb b.dims[i] (List.getElem_mem hi)
  unfold DimVal.isEmpty
  unfold DimVal.Contains at hCi
  simp only [decide_eq_true_eq]
  rcases hCi with h0 | ⟨h1, h2⟩
  · exact absurd h0 hStr
  · omega

theorem checkCallForInPlace_inv {aliasesA aliasesB inSyms outSyms : List Var} {attrs : CallAttrs}
    (h : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true) :
    (∀ v ∈ outSyms, v ∉ aliasesA) ∧
    (∀ v ∈ inSyms, v ∉ aliasesB) ∧
    (∃ j0 vB, outSyms[j0]? = some vB ∧ vB ∈ aliasesB ∧
      (∀ (j : Nat) (v : Var), outSyms[j]? = some v → v ∈ aliasesB → j = j0) ∧
      (∀ (i : Nat) (v : Var), inSyms[i]? = some v → v ∈ aliasesA →
        attrs.allowsInPlace j0 i inSyms.length = true)) := by
  unfold checkCallForInPlace at h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  rcases h with ⟨⟨⟨hOutNoA, hInNoB⟩, _⟩, hMatch⟩
  have h1 : ∀ v ∈ outSyms, v ∉ aliasesA := fun v hv => by
    rw [List.any_eq_false] at hOutNoA
    exact varIn_eq_false.mp (Bool.eq_false_iff.mpr (hOutNoA v hv))
  have h2 : ∀ v ∈ inSyms, v ∉ aliasesB := fun v hv => by
    rw [List.any_eq_false] at hInNoB
    exact varIn_eq_false.mp (Bool.eq_false_iff.mpr (hInNoB v hv))
  cases hFilt : (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) with
  | nil => rw [hFilt] at hMatch; cases hMatch
  | cons hd tl =>
    cases tl with
    | cons _ _ => rw [hFilt] at hMatch; cases hMatch
    | nil =>
      rcases hd with ⟨vB, j0⟩
      rw [hFilt] at hMatch
      dsimp only at hMatch
      have hMemFilt : (vB, j0) ∈ (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) := by
        rw [hFilt]; exact List.mem_cons_self
      rw [List.mem_filter] at hMemFilt
      rcases hMemFilt with ⟨hInZip, hvB⟩
      have hvBMem : vB ∈ aliasesB := varIn_eq_true.mp hvB
      have hj0 : outSyms[j0]? = some vB := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInZip
        have hk' : k < outSyms.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        have hkEq : k = j0 := by simpa using hgk.2
        subst k
        rw [List.getElem?_eq_getElem hk', hgk.1]
      refine ⟨h1, h2, j0, vB, hj0, hvBMem, ?_, ?_⟩
      · intro j v hj hv
        have hjLt : j < outSyms.length := (List.getElem?_eq_some_iff.mp hj).1
        have hZipMem : (v, j) ∈ outSyms.zipIdx := by
          have : outSyms.zipIdx[j]'(by simpa using hjLt) = (v, j) := by
            rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq]
            exact ⟨Option.some.inj ((List.getElem?_eq_getElem hjLt).symm.trans hj), rfl⟩
          rw [← this]; exact List.getElem_mem _
        have hFMem : (v, j) ∈ (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) :=
          List.mem_filter.mpr ⟨hZipMem, varIn_eq_true.mpr hv⟩
        rw [hFilt, List.mem_singleton, Prod.mk.injEq] at hFMem
        exact hFMem.2
      · intro i v hi hv
        rw [List.all_eq_true] at hMatch
        have hiLt : i < inSyms.length := (List.getElem?_eq_some_iff.mp hi).1
        have hZipMem : (v, i) ∈ inSyms.zipIdx := by
          have : inSyms.zipIdx[i]'(by simpa using hiLt) = (v, i) := by
            rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq]
            exact ⟨Option.some.inj ((List.getElem?_eq_getElem hiLt).symm.trans hi), rfl⟩
          rw [← this]; exact List.getElem_mem _
        have hRes := hMatch (v, i) hZipMem
        simpa [varIn_eq_true.mpr hv] using hRes

theorem lookupBuffers_cons_ok {env : Env} {w : Var} {rest : List Var} {bufs : List BufferVal}
    (h : lookupBuffers env (w :: rest) = .ok bufs) :
    ∃ bw brest, env.lookupBuf w = some bw ∧ lookupBuffers env rest = .ok brest ∧ bufs = bw :: brest := by
  rw [lookupBuffers_cons] at h
  cases hw : env.lookupBuf w with
  | none => rw [hw] at h; cases h
  | some bw =>
    rw [hw] at h
    cases hr : lookupBuffers env rest with
    | error _ => rw [hr] at h; cases h
    | ok brest =>
      rw [hr, Except.ok.injEq] at h
      exact ⟨bw, brest, rfl, rfl, h.symm⟩

theorem lookupBuffers_cons_mk {env : Env} {w : Var} {rest : List Var}
    {bw : BufferVal} {brest : List BufferVal}
    (hw : env.lookupBuf w = some bw) (hr : lookupBuffers env rest = .ok brest) :
    lookupBuffers env (w :: rest) = .ok (bw :: brest) := by
  rw [lookupBuffers_cons, hw, hr]

theorem lookupBuffers_getElem? {env : Env} :
    ∀ {syms : List Var} {bufs : List BufferVal},
      lookupBuffers env syms = .ok bufs →
      bufs.length = syms.length ∧
      ∀ (i : Nat) (v : Var) (b : BufferVal),
        syms[i]? = some v → bufs[i]? = some b → env.lookupBuf v = some b
  | [], bufs, h => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst bufs; exact ⟨rfl, fun _ _ _ hc => by simp at hc⟩
  | w :: rest, bufs, h => by
    obtain ⟨bw, brest, hw, hr, rfl⟩ := lookupBuffers_cons_ok h
    obtain ⟨hRL, hRG⟩ := lookupBuffers_getElem? hr
    refine ⟨by simp [hRL], fun i v b hv hb => ?_⟩
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hv hb
      subst v; subst b; exact hw
    | succ i' =>
      simp only [List.getElem?_cons_succ] at hv hb
      exact hRG i' v b hv hb

/-- Shared setup for the in-place transition `callStmt`: establishes all hypotheses of
    `cbSpec_step_of_rel` / `cb_valid_step_of_rel` and constructs the Phase-2 `EnvRel`
    after the call. -/
theorem phase1_transition_setup {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    {inSyms outSyms : List Var} {attrs : CallAttrs}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal}
    {aA aB : Alloc}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hGA : stOpt.heap.get? idA = some aA)
    (hGB : stOrig.heap.get? idB = some aB)
    (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true)
    (hInOpt : lookupBuffers envOpt inSyms = .ok inBufsOpt)
    (hInOrig : lookupBuffers envOrig inSyms = .ok inBufsOrig)
    (hOutOpt : lookupBuffers envOpt outSyms = .ok outBufsOpt)
    (hOutOrig : lookupBuffers envOrig outSyms = .ok outBufsOrig) :
    let φOut : AllocId → Option AllocId := fun id => if id == idA then some idB else φ id
    let maskOut : AllocId → Coord → Prop := fun id k =>
      if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True
    inBufsOpt.length = inBufsOrig.length ∧
    (∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 →
      BufRel φ b1 b2 ∧ BufMaskOk (fun _ _ => True) stOpt.heap b1) ∧
    outBufsOpt.length = outBufsOrig.length ∧
    (∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 →
      BufRel φOut b1 b2) ∧
    (∀ ob ∈ outBufsOpt, ∀ id a,
      ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) ∧
    (∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k)) ∧
    (∀ id1 id2, φOut id1 = some id2 →
      id1.id < stOpt.heap.allocs.length ∧ id2.id < stOrig.heap.allocs.length) ∧
    (∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1) ∧
    (∀ id : AllocId, stOpt.heap.allocs.length ≤ id.id → ∀ k, maskOut id k) ∧
    (∀ id1 id2 a1 a2, φOut id1 = some id2 →
      stOpt.heap.get? id1 = some a1 → stOrig.heap.get? id2 = some a2 →
      AllocCompat a1 a2 ∧
      (a1.alive = true → ∀ k, maskOut id1 k →
        ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) ∧
    (∀ hOpt', HeapMetaPreserved stOpt.heap hOpt' →
      EnvRel n₀ φOut maskOut aliasesB hOpt' (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig)) := by
  obtain ⟨hOutNoA, hInNoB, j0, vB, hj0, hvBMem, hUniqB, _⟩ := checkCallForInPlace_inv hCheck
  obtain ⟨hInLen1, hInGet1⟩ := lookupBuffers_getElem? hInOpt
  obtain ⟨hInLen2, hInGet2⟩ := lookupBuffers_getElem? hInOrig
  obtain ⟨hOutLen1, hOutGet1⟩ := lookupBuffers_getElem? hOutOpt
  obtain ⟨hOutLen2, hOutGet2⟩ := lookupBuffers_getElem? hOutOrig
  have hLookupEqEnv : ∀ (env : Env) (v : Var) (b : BufferVal),
      env.lookupBuf v = some b → env v = some (.buf b) := by
    intro env v b hl
    unfold Env.lookupBuf at hl
    cases hv : env v with
    | none => rw [hv] at hl; cases hl
    | some rv =>
      rw [hv, Option.bind_some] at hl
      cases rv <;> simp [RuntimeVal.asBuf?] at hl; subst b; rfl
  have hIdALt : idA.id < stOpt.heap.allocs.length := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
  obtain ⟨aA0, aB0, hGA0, hGB0, _, _, hCompAB0⟩ := hInv.compat_AB
  have haAEq : aA0 = aA := Option.some.inj (hGA0.symm.trans hGA)
  have haBEq : aB0 = aB := Option.some.inj (hGB0.symm.trans hGB)
  subst aA0; subst aB0
  have hBufBOut : outBufsOpt[j0]? = some bufBOpt := by
    have hjLt : j0 < outSyms.length := (List.getElem?_eq_some_iff.mp hj0).1
    have hjLt' : j0 < outBufsOpt.length := hOutLen1.symm ▸ hjLt
    have hL := hOutGet1 j0 vB outBufsOpt[j0] hj0 (List.getElem?_eq_getElem hjLt')
    have hE := (hInv.aliasesB_eq vB hvBMem).1
    have hL2 : envOpt.lookupBuf vB = some bufBOpt := by simp [Env.lookupBuf, hE, RuntimeVal.asBuf?]
    rw [List.getElem?_eq_getElem hjLt', Option.some.inj (hL.symm.trans hL2)]
  dsimp only
  refine ⟨hInLen1.trans hInLen2.symm, ?_, hOutLen1.trans hOutLen2.symm, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i b1 b2 hb1 hb2
    have hiLt : i < inSyms.length := hInLen1 ▸ (List.getElem?_eq_some_iff.mp hb1).1
    have hSym : inSyms[i]? = some inSyms[i] := List.getElem?_eq_getElem hiLt
    have hNotB : inSyms[i] ∉ aliasesB := hInNoB inSyms[i] (List.getElem_mem hiLt)
    have hL1 : (eraseVars aliasesB envOpt).lookupBuf inSyms[i] = some b1 := by
      unfold Env.lookupBuf; rw [eraseVars_eq_self hNotB]; exact hInGet1 i _ b1 hSym hb1
    have hL2 : (eraseVars aliasesB envOrig).lookupBuf inSyms[i] = some b2 := by
      unfold Env.lookupBuf; rw [eraseVars_eq_self hNotB]; exact hInGet2 i _ b2 hSym hb2
    have hLR := envRel_lookupBuf hInv.env_noB_rel inSyms[i]
    rw [hL1, hL2] at hLR
    exact ⟨hLR.1, fun _ _ _ _ _ _ => trivial⟩
  · intro j b1 b2 hb1 hb2
    have hjLt : j < outSyms.length := hOutLen1 ▸ (List.getElem?_eq_some_iff.mp hb1).1
    have hSym : outSyms[j]? = some outSyms[j] := List.getElem?_eq_getElem hjLt
    by_cases hMemB : outSyms[j] ∈ aliasesB
    · obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq outSyms[j] hMemB
      have hb1Eq : b1 = bufBOpt := Option.some.inj ((hOutGet1 j _ b1 hSym hb1).symm.trans (by simp [Env.lookupBuf, hE1, RuntimeVal.asBuf?]))
      have hb2Eq : b2 = bufBOrig := Option.some.inj ((hOutGet2 j _ b2 hSym hb2).symm.trans (by simp [Env.lookupBuf, hE2, RuntimeVal.asBuf?]))
      subst b1; subst b2
      exact ⟨hInv.bufB_meta.1, hInv.bufB_meta.2.1, hInv.bufB_meta.2.2,
        by rw [hInv.bufB_opt_bk, hInv.bufB_orig_bk]; simp [BackingRel]⟩
    · have hNotA : outSyms[j] ∉ aliasesA := hOutNoA outSyms[j] (List.getElem_mem hjLt)
      have hL1 : (eraseVars aliasesB envOpt).lookupBuf outSyms[j] = some b1 := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hOutGet1 j _ b1 hSym hb1
      have hL2 : (eraseVars aliasesB envOrig).lookupBuf outSyms[j] = some b2 := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hOutGet2 j _ b2 hSym hb2
      have hLR := envRel_lookupBuf hInv.env_noB_rel outSyms[j]
      rw [hL1, hL2] at hLR
      refine ⟨hLR.1.1, hLR.1.2.1, hLR.1.2.2.1, ?_⟩
      have hBk := hLR.1.2.2.2
      cases h1 : b1.backing with
      | none =>
        cases h2 : b2.backing with
        | none => trivial
        | const _ => rw [h1, h2] at hBk; cases hBk
        | alloc _ => rw [h1, h2] at hBk; cases hBk
      | const _ =>
        cases h2 : b2.backing with
        | none => rw [h1, h2] at hBk; cases hBk
        | const _ => rw [h1, h2] at hBk; exact hBk
        | alloc _ => rw [h1, h2] at hBk; cases hBk
      | alloc id1 =>
        cases h2 : b2.backing with
        | none => rw [h1, h2] at hBk; cases hBk
        | const _ => rw [h1, h2] at hBk; cases hBk
        | alloc id2 =>
          rw [h1, h2] at hBk
          have hNeA : id1 ≠ idA := by
            intro hEq; subst id1
            have hEnv1 := hLookupEqEnv envOpt outSyms[j] b1 (hOutGet1 j _ b1 hSym hb1)
            rcases hInv.idA_tracked outSyms[j] (.buf b1) hEnv1 h1 with hInA | hInB
            · exact hNotA hInA
            · exact hMemB hInB
          simp only [BackingRel, beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte]
          exact hBk
  · intro ob hobMem id a hBk hLt hG
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hobMem
    have hj' : j < outSyms.length := hOutLen1 ▸ hj
    have hSym : outSyms[j]? = some outSyms[j] := List.getElem?_eq_getElem hj'
    have hNotB : outSyms[j] ∉ aliasesB := by
      intro hMemB
      have hE1 := (hInv.aliasesB_eq outSyms[j] hMemB).1
      have hbEq : outBufsOpt[j] = bufBOpt := Option.some.inj
        ((hOutGet1 j _ outBufsOpt[j] hSym (List.getElem?_eq_getElem hj)).symm.trans
          (by simp [Env.lookupBuf, hE1, RuntimeVal.asBuf?]))
      rw [hbEq, hInv.bufB_opt_bk, BufBacking.alloc.injEq] at hBk
      have := hInv.n0_le_idA; subst id; omega
    have hEnv1 : eraseVars aliasesB envOpt outSyms[j] = some (.buf outBufsOpt[j]) := by
      rw [eraseVars_eq_self hNotB]
      exact hLookupEqEnv envOpt outSyms[j] outBufsOpt[j] (hOutGet1 j _ _ hSym (List.getElem?_eq_getElem hj))
    exact hInv.env_noB_rel.init_live outSyms[j] (.buf outBufsOpt[j]) id a hEnv1 hBk hLt hG
  · intro id hid
    have hNeA : id ≠ idA := by intro hEq; subst id; have := hInv.n0_le_idA; omega
    have hFix := hInv.st_rel.1.init_fixed id hid
    exact ⟨by simp [beq_false_of_ne hNeA, hFix.1], fun _ => by simp [beq_false_of_ne hNeA]⟩
  · intro id1 id2 hφ
    by_cases hA : id1 = idA
    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst id2
      exact ⟨hIdALt, hInv.idB_lt⟩
    · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
      exact hInv.st_rel.1.dom_lt id1 id2 hφ
  · intro i1 j1 i2 h1 h2
    by_cases hA1 : i1 = idA
    · subst i1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst i2
      by_cases hA2 : j1 = idA
      · exact hA2.symm
      · simp only [beq_false_of_ne hA2, Bool.false_eq_true, ↓reduceIte] at h2
        exact absurd h2 (hInv.idB_fresh_range j1)
    · simp only [beq_false_of_ne hA1, Bool.false_eq_true, ↓reduceIte] at h1
      by_cases hA2 : j1 = idA
      · subst j1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst i2
        exact absurd h1 (hInv.idB_fresh_range i1)
      · simp only [beq_false_of_ne hA2, Bool.false_eq_true, ↓reduceIte] at h2
        exact hInv.st_rel.1.inj i1 j1 i2 h1 h2
  · intro id hGe k
    have hNeA : id ≠ idA := by intro hEq; subst id; omega
    simp [beq_false_of_ne hNeA]
  · intro id1 id2 a1 a2 hφ hG1 hG2
    by_cases hA : id1 = idA
    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst id2
      have h1 : a1 = aA := Option.some.inj (hG1.symm.trans hGA)
      have h2 : a2 = aB := Option.some.inj (hG2.symm.trans hGB)
      subst a1; subst a2
      refine ⟨hCompAB0, fun _ k hk hNotW => ?_⟩
      simp only [beq_self_eq_true, ↓reduceIte] at hk
      exact absurd hk hNotW
    · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
      obtain ⟨hComp, hCells⟩ := hInv.st_rel.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
      exact ⟨hComp, fun hAl k _ _ => hCells hAl k trivial⟩
  · intro hOpt' hMetaOpt
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro v
      by_cases hInA : v ∈ aliasesA
      · rw [eraseVars_eq_none hInA, eraseVars_eq_none hInA]; trivial
      · rw [eraseVars_eq_self hInA, eraseVars_eq_self hInA]
        by_cases hInB : v ∈ aliasesB
        · obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq v hInB
          rw [hE1, hE2]
          unfold ValRel BufRel
          exact ⟨hInv.bufB_meta.1, hInv.bufB_meta.2.1, hInv.bufB_meta.2.2,
            by rw [hInv.bufB_opt_bk, hInv.bufB_orig_bk]; simp [BackingRel]⟩
        · have hVR := hInv.env_noB_rel.val_rel v
          rw [eraseVars_eq_self hInB, eraseVars_eq_self hInB] at hVR
          cases hv1 : envOpt v with
          | none =>
            cases hv2 : envOrig v with
            | none => trivial
            | some _ => rw [hv1, hv2] at hVR; exact hVR
          | some r1 =>
            cases hv2 : envOrig v with
            | none => rw [hv1, hv2] at hVR; exact hVR
            | some r2 =>
              rw [hv1, hv2] at hVR
              have hNotA : ¬ ValHasAllocId idA r1 := fun hHas =>
                (hInv.idA_tracked v r1 hv1 hHas).elim hInA hInB
              have hBkUpd : ∀ {bk1 bk2 : BufBacking}, BackingRel φ bk1 bk2 → bk1 ≠ .alloc idA →
                  BackingRel (fun id => if id == idA then some idB else φ id) bk1 bk2 := by
                intro bk1 bk2 hbk hne
                cases bk1 with
                | none => cases bk2 with | none => trivial | const _ => cases hbk | alloc _ => cases hbk
                | const _ => cases bk2 with | none => cases hbk | const _ => exact hbk | alloc _ => cases hbk
                | alloc id1 =>
                  cases bk2 with
                  | none => cases hbk
                  | const _ => cases hbk
                  | alloc id2 =>
                    have hNe : id1 ≠ idA := fun h => hne (h ▸ rfl)
                    simp only [BackingRel, beq_false_of_ne hNe, Bool.false_eq_true, ↓reduceIte]
                    exact hbk
              cases r1 with
              | int _ => cases r2 with | int _ => exact hVR | buf _ => cases hVR | ptr _ => cases hVR | task _ => cases hVR
              | buf b1 =>
                cases r2 with
                | int _ => cases hVR
                | ptr _ => cases hVR
                | task _ => cases hVR
                | buf b2 =>
                  rcases hVR with ⟨h1, h2, h3, hbk⟩
                  exact ⟨h1, h2, h3, hBkUpd hbk hNotA⟩
              | ptr p1 =>
                cases r2 with
                | int _ => cases hVR
                | buf _ => cases hVR
                | task _ => cases hVR
                | ptr p2 =>
                  cases p1 with
                  | none => cases p2 with | none => trivial | some _ => cases hVR
                  | some q1 =>
                    cases p2 with
                    | none => cases hVR
                    | some q2 =>
                      rcases hVR with ⟨hc, hbk⟩
                      exact ⟨hc, hBkUpd hbk hNotA⟩
              | task _ => cases r2 with | int _ => cases hVR | buf _ => cases hVR | ptr _ => cases hVR | task _ => exact hVR
    · intro v b hv id a hBk hG' c hc
      by_cases hIdA : id = idA
      · subst id
        simp only [beq_self_eq_true, ↓reduceIte]
        by_cases hInA : v ∈ aliasesA
        · rw [eraseVars_eq_none hInA] at hv; cases hv
        · rw [eraseVars_eq_self hInA] at hv
          have hInB : v ∈ aliasesB := (hInv.idA_tracked v (.buf b) hv hBk).elim (fun h => absurd h hInA) (fun h => h)
          have hbEq : b = bufBOpt := by
            have hE1 := (hInv.aliasesB_eq v hInB).1
            have := hv.symm.trans hE1; simp only [Option.some.injEq, RuntimeVal.buf.injEq] at this; exact this
          subst b
          obtain ⟨aA', hGA', hDA', _, _, _⟩ := hMetaOpt idA aA hGA
          have haEq : a = aA' := Option.some.inj (hG'.symm.trans hGA')
          subst a
          rw [hDA']
          exact ⟨bufBOpt, List.mem_of_getElem? hBufBOut, hInv.bufB_opt_bk,
            buf_isEmpty_false_of_contains hInv.bufB_nb hc, c, hc, rfl⟩
      · simp [beq_false_of_ne hIdA]
    · intro v rv hv hNotB id hHas k
      by_cases hInA : v ∈ aliasesA
      · rw [eraseVars_eq_none hInA] at hv; cases hv
      · rw [eraseVars_eq_self hInA] at hv
        have hNeA : id ≠ idA := fun hEq =>
          (hInv.idA_tracked v rv hv (hEq ▸ hHas)).elim hInA hNotB
        simp [beq_false_of_ne hNeA]
    · intro v b hv
      by_cases hInA : v ∈ aliasesA
      · rw [eraseVars_eq_none hInA] at hv; cases hv
      · rw [eraseVars_eq_self hInA] at hv
        by_cases hInB : v ∈ aliasesB
        · have hbEq : b = bufBOpt := by
            have hE1 := (hInv.aliasesB_eq v hInB).1
            have := hv.symm.trans hE1; simp only [Option.some.injEq, RuntimeVal.buf.injEq] at this; exact this
          subst b; exact hInv.bufB_range
        · exact hInv.env_noB_rel.range_ok v b (by rw [eraseVars_eq_self hInB]; exact hv)
    · intro v rv id a hv hHas hLt hG'
      by_cases hInA : v ∈ aliasesA
      · rw [eraseVars_eq_none hInA] at hv; cases hv
      · rw [eraseVars_eq_self hInA] at hv
        have hNotB : v ∉ aliasesB := by
          intro hInB
          have hE1 := (hInv.aliasesB_eq v hInB).1
          have hEq : rv = .buf bufBOpt := Option.some.inj (hv.symm.trans hE1)
          subst rv; simp only [ValHasAllocId, hInv.bufB_opt_bk, BufBacking.alloc.injEq] at hHas
          have := hInv.n0_le_idA; subst id; omega
        have hLt0 : id.id < stOpt.heap.allocs.length := Nat.lt_of_lt_of_le hLt hInv.st_rel.1.n0_le_opt
        have hG0 : stOpt.heap.get? id = some stOpt.heap.allocs[id.id] := List.getElem?_eq_getElem hLt0
        obtain ⟨a', hGa', _, _, _, hAl'⟩ := hMetaOpt id _ hG0
        have haEq : a = a' := Option.some.inj (hG'.symm.trans hGa')
        subst a; rw [hAl']
        exact hInv.env_noB_rel.init_live v rv id _ (by rw [eraseVars_eq_self hNotB]; exact hv) hHas hLt hG0

theorem phase1_call_sound {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
    {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env}
    {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hP : isPureExprList scalars = true)
    (hCalls : AllCallsInSpec spec (.callStmt opId inSyms outSyms scalars attrs))
    (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true)
    (hNoBSc : exprListMentionsAny aliasesB scalars = false)
    (hEv : EvalStmt rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt')) :
    ∃ (maskOut : AllocId → Coord → Prop) (stOrig' : RuntimeState),
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig') ∧
      StateRel n₀ (fun id => if id == idA then some idB else φ id) maskOut stOpt' stOrig' ∧
      (∀ id, id ≠ idA → ∀ k, maskOut id k) ∧
      EnvRel n₀ (fun id => if id == idA then some idB else φ id) maskOut aliasesB
        stOpt'.heap (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig) ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | call_ok hInOpt hOutOpt hScOpt hOpOpt hCbOpt =>
    rename_i st1Opt inBufsOpt outBufsOpt scVals cbOpt hOpt'
    obtain ⟨f, hfMem, se, hk⟩ := hCalls
    obtain ⟨opSpec, cbSpec0, hOpSpec, hRtOp, hMatch, _, _⟩ := hRef.ops_refine f hfMem opId se attrs hk
    have hCbEq : cbOpt = cbSpec0 := Option.some.inj (hOpOpt.symm.trans hRtOp)
    subst cbOpt
    obtain ⟨hOutNoA, hInNoB, _⟩ := checkCallForInPlace_inv hCheck
    have hInLookupOrig : ∃ inBufsOrig, lookupBuffers envOrig inSyms = .ok inBufsOrig := by
      have hAux : ∀ (syms : List Var) (bs : List BufferVal),
          (∀ v ∈ syms, v ∉ aliasesB) →
          lookupBuffers envOpt syms = .ok bs →
          ∃ bs', lookupBuffers envOrig syms = .ok bs' := by
        intro syms; induction syms with
        | nil => intro _ _ _; exact ⟨[], rfl⟩
        | cons w rest ih =>
          intro bs hNB hL
          obtain ⟨bw, brest, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL
          have hNotBw := hNB w List.mem_cons_self
          have hRelW := envRel_lookupBuf hInv.env_noB_rel w
          have hLwE : (eraseVars aliasesB envOpt).lookupBuf w = some bw := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hNotBw]; exact hLw
          rw [hLwE] at hRelW
          cases hLw2 : envOrig.lookupBuf w with
          | none =>
            have hLw2E : (eraseVars aliasesB envOrig).lookupBuf w = none := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hNotBw]; exact hLw2
            rw [hLw2E] at hRelW; cases hRelW
          | some bw2 =>
            obtain ⟨brest', hLr'⟩ := ih brest (fun v hv => hNB v (List.mem_cons_of_mem _ hv)) hLr
            exact ⟨bw2 :: brest', lookupBuffers_cons_mk hLw2 hLr'⟩
      exact hAux inSyms inBufsOpt hInNoB hInOpt
    obtain ⟨inBufsOrig, hInOrig⟩ := hInLookupOrig
    have hOutLookupOrig : ∃ outBufsOrig, lookupBuffers envOrig outSyms = .ok outBufsOrig := by
      have hAux : ∀ (syms : List Var) (bs : List BufferVal),
          lookupBuffers envOpt syms = .ok bs →
          ∃ bs', lookupBuffers envOrig syms = .ok bs' := by
        intro syms; induction syms with
        | nil => intro _ _; exact ⟨[], rfl⟩
        | cons w rest ih =>
          intro bs hL
          obtain ⟨bw, brest, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL
          have hLw2Ex : ∃ bw2, envOrig.lookupBuf w = some bw2 := by
            by_cases hMemB : w ∈ aliasesB
            · exact ⟨bufBOrig, by simp [Env.lookupBuf, (hInv.aliasesB_eq w hMemB).2, RuntimeVal.asBuf?]⟩
            · have hRelW := envRel_lookupBuf hInv.env_noB_rel w
              have hLwE : (eraseVars aliasesB envOpt).lookupBuf w = some bw := by
                unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hLw
              rw [hLwE] at hRelW
              cases hLw2 : envOrig.lookupBuf w with
              | none =>
                have hLw2E : (eraseVars aliasesB envOrig).lookupBuf w = none := by
                  unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hLw2
                rw [hLw2E] at hRelW; cases hRelW
              | some bw2 => exact ⟨bw2, rfl⟩
          obtain ⟨bw2, hLw2⟩ := hLw2Ex
          obtain ⟨brest', hLr'⟩ := ih brest hLr
          exact ⟨bw2 :: brest', lookupBuffers_cons_mk hLw2 hLr'⟩
      exact hAux outSyms outBufsOpt hOutOpt
    obtain ⟨outBufsOrig, hOutOrig⟩ := hOutLookupOrig
    have hScAgOpt : ∀ v, exprMentionsVarList v scalars = true → envOpt v = eraseVars aliasesB envOpt v := by
      intro v hv
      have hNotB : v ∉ aliasesB := by
        intro hMem; unfold exprListMentionsAny at hNoBSc
        have : aliasesB.any (fun w => exprMentionsVarList w scalars) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
        rw [this] at hNoBSc; cases hNoBSc
      exact (eraseVars_eq_self hNotB).symm
    have hScAgOrig : ∀ v, exprMentionsVarList v scalars = true → envOrig v = eraseVars aliasesB envOrig v := by
      intro v hv
      have hNotB : v ∉ aliasesB := by
        intro hMem; unfold exprListMentionsAny at hNoBSc
        have : aliasesB.any (fun w => exprMentionsVarList w scalars) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
        rw [this] at hNoBSc; cases hNoBSc
      exact (eraseVars_eq_self hNotB).symm
    rw [evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars envOpt (eraseVars aliasesB envOpt) stOpt hScAgOpt] at hScOpt
    have hScR := evalIntExprList_rel rtEnv.exprFns (fun _ => true) scalars
      (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP hInv.env_noB_rel.val_rel
    rw [hScOpt] at hScR
    cases hScOrig : evalIntExprList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig scalars with
    | error _ => rw [hScOrig] at hScR; cases hScR
    | ok pSc =>
      rcases pSc with ⟨scOrig, st1Orig⟩
      rw [hScOrig] at hScR; rcases hScR with ⟨hScEq, hS1, hT1⟩
      subst st1Opt; subst st1Orig; subst scVals
      rw [← evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars envOrig (eraseVars aliasesB envOrig) stOrig hScAgOrig] at hScOrig
      obtain ⟨aA, aB, hGA, hGB, _, _, _⟩ := hInv.compat_AB
      obtain ⟨hInLen, hInRel, hOutLen, hOutRel, hOutIL, hInitOut, hDomOut, hInjOut, hFreshOut, hCompatOut, hMkEnv2⟩ :=
        phase1_transition_setup hInv hGA hGB hCheck hInOpt hInOrig hOutOpt hOutOrig
      obtain ⟨hOrig', hCbOrig, hH', hM1, hM2⟩ := cbSpec_step_of_rel hInv.st_rel.1 hMatch hCbOpt
        hInLen hInRel hOutLen hOutRel hOutIL hInitOut hDomOut hInjOut hFreshOut hCompatOut
      have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
      refine ⟨fun id k => if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True,
        { stOrig with heap := hOrig' },
        .call_ok hInOrig hOutOrig (by rw [hFn]; exact hScOrig) (by simp [rtEnvSpec, hOpSpec]) hCbOrig,
        ⟨hH', hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩,
        fun id hNe _ => by simp [beq_false_of_ne hNe],
        hMkEnv2 hOpt' hM1, hM1, hM2⟩

theorem phase1_call_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
    {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env}
    {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hP : isPureExprList scalars = true)
    (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true)
    (hNoBSc : exprListMentionsAny aliasesB scalars = false)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig')) :
    ∃ (maskOut : AllocId → Coord → Prop) (stOpt' : RuntimeState),
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt') ∧
      StateRel n₀ (fun id => if id == idA then some idB else φ id) maskOut stOpt' stOrig' ∧
      (∀ id, id ≠ idA → ∀ k, maskOut id k) ∧
      EnvRel n₀ (fun id => if id == idA then some idB else φ id) maskOut aliasesB
        stOpt'.heap (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig) ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with
  | call_ok hInOrig hOutOrig hScOrig hOpOrig hCbOrig hVal =>
    rename_i st1Orig inBufsOrig outBufsOrig scVals cbOrig hOrig'
    obtain ⟨f, hfMem, se, opSpec, hk, hOpSpec, hValOrig, hDefOrig⟩ := hVal
    obtain ⟨opSpec', cb', hOp', hRt', hMatch, hTotal, _, _⟩ := hRef.ops_refine f hfMem opId se attrs hk
    have hOpEq : opSpec' = opSpec := Option.some.inj (hOp'.symm.trans hOpSpec)
    have hCbEq : cb' = cbOrig := Option.some.inj (hRt'.symm.trans hOpOrig)
    subst opSpec'; subst cb'
    obtain ⟨hOutNoA, hInNoB, j0, vB, hj0, hvBMem, hUniqB, hAllowsA⟩ := checkCallForInPlace_inv hCheck
    have hInLookupOpt : ∃ inBufsOpt, lookupBuffers envOpt inSyms = .ok inBufsOpt := by
      have hAux : ∀ (syms : List Var) (bs : List BufferVal),
          (∀ v ∈ syms, v ∉ aliasesB) →
          lookupBuffers envOrig syms = .ok bs →
          ∃ bs', lookupBuffers envOpt syms = .ok bs' := by
        intro syms; induction syms with
        | nil => intro _ _ _; exact ⟨[], rfl⟩
        | cons w rest ih =>
          intro bs hNB hL
          obtain ⟨bw, brest, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL
          have hNotBw := hNB w List.mem_cons_self
          have hRelW := envRel_lookupBuf hInv.env_noB_rel w
          have hLwE : (eraseVars aliasesB envOrig).lookupBuf w = some bw := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hNotBw]; exact hLw
          rw [hLwE] at hRelW
          cases hLw1 : envOpt.lookupBuf w with
          | none =>
            have hLw1E : (eraseVars aliasesB envOpt).lookupBuf w = none := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hNotBw]; exact hLw1
            rw [hLw1E] at hRelW; cases hRelW
          | some bw1 =>
            obtain ⟨brest', hLr'⟩ := ih brest (fun v hv => hNB v (List.mem_cons_of_mem _ hv)) hLr
            exact ⟨bw1 :: brest', lookupBuffers_cons_mk hLw1 hLr'⟩
      exact hAux inSyms inBufsOrig hInNoB hInOrig
    obtain ⟨inBufsOpt, hInOpt⟩ := hInLookupOpt
    have hOutLookupOpt : ∃ outBufsOpt, lookupBuffers envOpt outSyms = .ok outBufsOpt := by
      have hAux : ∀ (syms : List Var) (bs : List BufferVal),
          lookupBuffers envOrig syms = .ok bs →
          ∃ bs', lookupBuffers envOpt syms = .ok bs' := by
        intro syms; induction syms with
        | nil => intro _ _; exact ⟨[], rfl⟩
        | cons w rest ih =>
          intro bs hL
          obtain ⟨bw, brest, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL
          have hLw1Ex : ∃ bw1, envOpt.lookupBuf w = some bw1 := by
            by_cases hMemB : w ∈ aliasesB
            · exact ⟨bufBOpt, by simp [Env.lookupBuf, (hInv.aliasesB_eq w hMemB).1, RuntimeVal.asBuf?]⟩
            · have hRelW := envRel_lookupBuf hInv.env_noB_rel w
              have hLwE : (eraseVars aliasesB envOrig).lookupBuf w = some bw := by
                unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hLw
              rw [hLwE] at hRelW
              cases hLw1 : envOpt.lookupBuf w with
              | none =>
                have hLw1E : (eraseVars aliasesB envOpt).lookupBuf w = none := by
                  unfold Env.lookupBuf; rw [eraseVars_eq_self hMemB]; exact hLw1
                rw [hLw1E] at hRelW; cases hRelW
              | some bw1 => exact ⟨bw1, rfl⟩
          obtain ⟨bw1, hLw1⟩ := hLw1Ex
          obtain ⟨brest', hLr'⟩ := ih brest hLr
          exact ⟨bw1 :: brest', lookupBuffers_cons_mk hLw1 hLr'⟩
      exact hAux outSyms outBufsOrig hOutOrig
    obtain ⟨outBufsOpt, hOutOpt⟩ := hOutLookupOpt
    have hScAgOpt : ∀ v, exprMentionsVarList v scalars = true → envOpt v = eraseVars aliasesB envOpt v := by
      intro v hv
      have hNotB : v ∉ aliasesB := by
        intro hMem; unfold exprListMentionsAny at hNoBSc
        have : aliasesB.any (fun w => exprMentionsVarList w scalars) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
        rw [this] at hNoBSc; cases hNoBSc
      exact (eraseVars_eq_self hNotB).symm
    have hScAgOrig : ∀ v, exprMentionsVarList v scalars = true → envOrig v = eraseVars aliasesB envOrig v := by
      intro v hv
      have hNotB : v ∉ aliasesB := by
        intro hMem; unfold exprListMentionsAny at hNoBSc
        have : aliasesB.any (fun w => exprMentionsVarList w scalars) = true := List.any_eq_true.mpr ⟨v, hMem, hv⟩
        rw [this] at hNoBSc; cases hNoBSc
      exact (eraseVars_eq_self hNotB).symm
    rw [evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars envOrig (eraseVars aliasesB envOrig) stOrig hScAgOrig] at hScOrig
    have hScR := evalIntExprList_rel rtEnv.exprFns (fun _ => true) scalars
      (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP hInv.env_noB_rel.val_rel
    rw [hScOrig] at hScR
    cases hScOpt : evalIntExprList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt scalars with
    | error _ => rw [hScOpt] at hScR; cases hScR
    | ok pSc =>
      rcases pSc with ⟨scOpt, st1Opt⟩
      rw [hScOpt] at hScR; rcases hScR with ⟨hScEq, hS1, hT1⟩
      subst st1Opt; subst st1Orig; subst scOpt
      rw [← evalIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) scalars envOpt (eraseVars aliasesB envOpt) stOpt hScAgOpt] at hScOpt
      obtain ⟨aA, aB, hGA, hGB, _, _, _⟩ := hInv.compat_AB
      obtain ⟨hInLen, hInRel, hOutLen, hOutRel, hOutIL, hInitOut, hDomOut, hInjOut, hFreshOut, hCompatOut, hMkEnv2⟩ :=
        phase1_transition_setup hInv hGA hGB hCheck hInOpt hInOrig hOutOpt hOutOrig
      obtain ⟨hInLenS, hInL1⟩ := lookupBuffers_getElem? hInOpt
      obtain ⟨hOutLenS, hOutL1⟩ := lookupBuffers_getElem? hOutOpt
      have hBufOfLookup : ∀ (v : Var) (b : BufferVal), envOpt.lookupBuf v = some b → envOpt v = some (.buf b) := by
        intro v b hl
        unfold Env.lookupBuf at hl
        cases hv : envOpt v with
        | none => rw [hv] at hl; cases hl
        | some rv => rw [hv, Option.bind_some] at hl; cases rv <;> simp [RuntimeVal.asBuf?] at hl; subst b; rfl
      have hInSymsLen : inSyms.length = f.inputs.length := by
        rw [← hInLenS, hInLen, hValOrig.1]
      have hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
          inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob →
          ib.isEmpty = false → ob.isEmpty = false →
          ib.backing = .alloc id → ob.backing = .alloc id →
          attrs.allowsInPlace j i f.inputs.length = true := by
        intro i j ib ob id hi hj hibNe hobNe hibBk hobBk
        by_cases hIdA : id = idA
        · subst id
          have hiLt : i < inSyms.length := hInLenS ▸ (List.getElem?_eq_some_iff.mp hi).1
          have hjLt : j < outSyms.length := hOutLenS ▸ (List.getElem?_eq_some_iff.mp hj).1
          have hEnvI := hBufOfLookup inSyms[i] ib (hInL1 i inSyms[i] ib (List.getElem?_eq_getElem hiLt) hi)
          have hEnvJ := hBufOfLookup outSyms[j] ob (hOutL1 j outSyms[j] ob (List.getElem?_eq_getElem hjLt) hj)
          have hInA : inSyms[i] ∈ aliasesA :=
            (hInv.idA_tracked inSyms[i] (.buf ib) hEnvI hibBk).elim (fun h => h)
              (fun h => absurd h (hInNoB inSyms[i] (List.getElem_mem hiLt)))
          have hOutB : outSyms[j] ∈ aliasesB :=
            (hInv.idA_tracked outSyms[j] (.buf ob) hEnvJ hobBk).elim
              (fun h => absurd h (hOutNoA outSyms[j] (List.getElem_mem hjLt))) (fun h => h)
          have hjEq : j = j0 := hUniqB j outSyms[j] (List.getElem?_eq_getElem hjLt) hOutB
          subst j
          rw [← hInSymsLen]
          exact hAllowsA i inSyms[i] (List.getElem?_eq_getElem hiLt) hInA
        · have hiLt : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1
          have hjLt : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
          obtain ⟨hBi, _⟩ := hInRel i ib inBufsOrig[i] hi (List.getElem?_eq_getElem hiLt)
          have hBo := hOutRel j ob outBufsOrig[j] hj (List.getElem?_eq_getElem hjLt)
          have hBki := hBi.2.2.2; rw [hibBk] at hBki
          cases h2i : inBufsOrig[i].backing <;> simp [h2i, BackingRel] at hBki
          rename_i id2i
          have hBko := hBo.2.2.2; rw [hobBk] at hBko
          cases h2o : outBufsOrig[j].backing <;> simp [h2o, BackingRel, beq_false_of_ne hIdA] at hBko
          rename_i id2o
          have hIdEq : id2i = id2o := Option.some.inj (hBki.symm.trans hBko)
          subst id2o
          exact hValOrig.2.2.2.2.2.2 i j inBufsOrig[i] outBufsOrig[j] id2i
            (List.getElem?_eq_getElem hiLt) (List.getElem?_eq_getElem hjLt)
            ((bufRel_isEmpty hBi).symm.trans hibNe) ((bufRel_isEmpty hBo).symm.trans hobNe) h2i h2o
      obtain ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hM1, hM2⟩ :=
        cb_valid_step_of_rel hInv.st_rel.1 hMatch hTotal hCbOrig hValOrig hDefOrig
          hInLen hInRel hOutLen hOutRel hInPlaceOk hOutIL hInitOut hDomOut hInjOut hFreshOut hCompatOut
      refine ⟨fun id k => if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True,
        { stOpt with heap := hOpt' },
        .call_ok hInOpt hOutOpt hScOpt hOpOrig hCbOpt ⟨f, hfMem, se, opSpec, hk, hOpSpec, hValOpt, hDefOpt⟩,
        ⟨hH', hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩,
        fun id hNe _ => by simp [beq_false_of_ne hNe],
        hMkEnv2 hOpt' hM1, hM1, hM2⟩

theorem checkStmtsForInPlace_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {aliasesA aliasesB : List Var} :
    ∀ {stmts : List Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq stmts = true →
      AllCallsInSpecList spec stmts →
      checkStmtsForInPlace aliasesA aliasesB stmts = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmts rtEnv envOpt stOpt stmts (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOrig' : RuntimeState),
        EvalStmts (rtEnvSpec opEnv) envOrig stOrig stmts (.ok stOrig') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkStmtsForInPlace] at hChk
  | s :: rest, φ, stOpt, stOrig, stOpt', envOpt, envOrig, hP, hCalls, hChk, hInv, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    rcases hCalls with ⟨hCallS, hCallRest⟩
    cases hEv with
    | cons_ok hEvS hEvRest =>
      rename_i stMidOpt
      have hBeforeCase : stmtMentionsAny aliasesB s = false →
          checkStmtsForInPlace aliasesA aliasesB rest = true →
          ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOrig' : RuntimeState),
            EvalStmts (rtEnvSpec opEnv) envOrig stOrig (s :: rest) (.ok stOrig') ∧
            StateRel n₀ φ' mask' stOpt' stOrig' ∧
            (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
            PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
            HeapMetaPreserved stOpt.heap stOpt'.heap ∧
            HeapMetaPreserved stOrig.heap stOrig'.heap := by
        intro hNMB hChkRest
        have hEvSEr := evalStmt_env_congr_mentions hP.1 (eraseVars_eq_of_not_mentions hNMB) hEvS
        obtain ⟨φ₁, stMidOrig, hEvSOrigEr, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
          evalStmt_lockstep_sound_to_spec hRef hP.1 hCallS (stmtNoMaskEscape_nil_of_pureSeq s hP.1)
            hInv.st_rel hInv.env_noB_rel hEvSEr
        have hEvSOrig := evalStmt_env_congr_mentions hP.1
          (fun v hv => (eraseVars_eq_of_not_mentions hNMB v hv).symm) hEvSOrigEr
        have hInv₁ := phase1Inv_of_before_step hInv hSt₁ hExt₁ hM1Opt hM1Orig
        obtain ⟨φ₂, mask₂, stOrig', hEvRestOrig, hSt₂, hMask₂, hExt₂, hM2Opt, hM2Orig⟩ :=
          checkStmtsForInPlace_sound_to_spec hRef hP.2 hCallRest hChkRest hInv₁ hEvRest
        have hExtStep : PhiExt stOpt.heap stOrig.heap
            (fun id => if id == idA then some idB else φ id)
            (fun id => if id == idA then some idB else φ₁ id) := by
          refine ⟨fun id1 id2 h1 => ?_, fun id1 id2 h2 => ?_⟩
          · by_cases hA : id1 = idA
            · subst hA; simpa using h1
            · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1 ⊢
              exact hExt₁.1 id1 id2 h1
          · by_cases hA : id1 = idA
            · subst hA; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst h2
              exact Or.inl (by simp)
            · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h2 ⊢
              exact hExt₁.2 id1 id2 h2
        exact ⟨φ₂, mask₂, stOrig', .cons_ok hEvSOrig hEvRestOrig, hSt₂, hMask₂,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExtStep hExt₂,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
      unfold checkStmtsForInPlace at hChk
      cases s with
      | callStmt opId inSyms outSyms scalars attrs =>
        dsimp only at hChk
        split at hChk
        · rename_i hHit
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hHit
          rcases hHit with ⟨⟨⟨hChkCall, hNoBSc⟩, hNoARest⟩, hNoEscRest⟩
          obtain ⟨mask₁, stMidOrig, hCallOrig, hSt₁, hMask₁, hEnvAfter, hM1Opt, hM1Orig⟩ :=
            phase1_call_sound hRef hInv hP.1 hCallS hChkCall hNoBSc hEvS
          have hEvRestEr := evalStmts_env_congr_mentions hP.2 (eraseVars_eq_of_not_mentions_list hNoARest) hEvRest
          obtain ⟨φ₂, stOrig', hRestOrigEr, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
            evalStmts_lockstep_sound_to_spec hRef hP.2 hCallRest hNoEscRest hSt₁ hEnvAfter hEvRestEr
          have hRestOrig := evalStmts_env_congr_mentions hP.2
            (fun v hv => (eraseVars_eq_of_not_mentions_list hNoARest v hv).symm) hRestOrigEr
          have hExtAll : PhiExt stOpt.heap stOrig.heap
              (fun id => if id == idA then some idB else φ id) φ₂ := by
            refine ⟨hExt₂.1, fun id1 id2 h2 => ?_⟩
            rcases hExt₂.2 id1 id2 h2 with hOld | ⟨hGe1, hGe2⟩
            · exact Or.inl hOld
            · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Opt) hGe1,
                Nat.le_trans (heapMetaPreserved_length_le hM1Orig) hGe2⟩
          exact ⟨φ₂, mask₁, stOrig', .cons_ok hCallOrig hRestOrig, hSt₂, hMask₁, hExtAll,
            heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
        · split at hChk
          · rename_i hNMB
            simp only [Bool.not_eq_true'] at hNMB
            exact hBeforeCase hNMB hChk
          · cases hChk
      | nop | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | block _ | loop _ _ _ _ _
      | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _
      | cropBuffer _ _ _ _ | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _
      | sliceDim _ _ _ _ _ | transpose _ _ _ _ | async _ _ _ | check _ =>
        dsimp only at hChk
        split at hChk
        · rename_i hNMB
          simp only [Bool.not_eq_true'] at hNMB
          exact hBeforeCase hNMB hChk
        · cases hChk

theorem checkStmtsForInPlace_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {aliasesA aliasesB : List Var} :
    ∀ {stmts : List Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq stmts = true →
      checkStmtsForInPlace aliasesA aliasesB stmts = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmtsValid opEnv spec rtEnv envOrig stOrig stmts (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOpt' : RuntimeState),
        EvalStmtsValid opEnv spec rtEnv envOpt stOpt stmts (.ok stOpt') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, hChk, _, _ => by simp [checkStmtsForInPlace] at hChk
  | s :: rest, φ, stOpt, stOrig, stOrig', envOpt, envOrig, hP, hChk, hInv, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with
    | cons_ok hEvS hEvRest =>
      rename_i stMidOrig
      have hBeforeCase : stmtMentionsAny aliasesB s = false →
          checkStmtsForInPlace aliasesA aliasesB rest = true →
          ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOpt' : RuntimeState),
            EvalStmtsValid opEnv spec rtEnv envOpt stOpt (s :: rest) (.ok stOpt') ∧
            StateRel n₀ φ' mask' stOpt' stOrig' ∧
            (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
            PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
            HeapMetaPreserved stOpt.heap stOpt'.heap ∧
            HeapMetaPreserved stOrig.heap stOrig'.heap := by
        intro hNMB hChkRest
        have hEvSEr := evalStmtValid_env_congr_mentions hP.1 (eraseVars_eq_of_not_mentions hNMB) hEvS
        obtain ⟨φ₁, stMidOpt, hEvSOptEr, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ :=
          evalStmtValid_lockstep_complete hRef hP.1 (stmtNoMaskEscape_nil_of_pureSeq s hP.1)
            hInv.st_rel hInv.env_noB_rel hEvSEr
        have hEvSOpt := evalStmtValid_env_congr_mentions hP.1
          (fun v hv => (eraseVars_eq_of_not_mentions hNMB v hv).symm) hEvSOptEr
        have hInv₁ := phase1Inv_of_before_step hInv hSt₁ hExt₁ hM1Opt hM1Orig
        obtain ⟨φ₂, mask₂, stOpt', hEvRestOpt, hSt₂, hMask₂, hExt₂, hM2Opt, hM2Orig⟩ :=
          checkStmtsForInPlace_complete hRef hP.2 hChkRest hInv₁ hEvRest
        have hExtStep : PhiExt stOpt.heap stOrig.heap
            (fun id => if id == idA then some idB else φ id)
            (fun id => if id == idA then some idB else φ₁ id) := by
          refine ⟨fun id1 id2 h1 => ?_, fun id1 id2 h2 => ?_⟩
          · by_cases hA : id1 = idA
            · subst hA; simpa using h1
            · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1 ⊢
              exact hExt₁.1 id1 id2 h1
          · by_cases hA : id1 = idA
            · subst hA; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst h2
              exact Or.inl (by simp)
            · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h2 ⊢
              exact hExt₁.2 id1 id2 h2
        exact ⟨φ₂, mask₂, stOpt', .cons_ok hEvSOpt hEvRestOpt, hSt₂, hMask₂,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExtStep hExt₂,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
      unfold checkStmtsForInPlace at hChk
      cases s with
      | callStmt opId inSyms outSyms scalars attrs =>
        dsimp only at hChk
        split at hChk
        · rename_i hHit
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hHit
          rcases hHit with ⟨⟨⟨hChkCall, hNoBSc⟩, hNoARest⟩, hNoEscRest⟩
          obtain ⟨mask₁, stMidOpt, hCallOpt, hSt₁, hMask₁, hEnvAfter, hM1Opt, hM1Orig⟩ :=
            phase1_call_complete hRef hInv hP.1 hChkCall hNoBSc hEvS
          have hEvRestEr := evalStmtsValid_env_congr_mentions hP.2 (eraseVars_eq_of_not_mentions_list hNoARest) hEvRest
          obtain ⟨φ₂, stOpt', hRestOptEr, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ :=
            evalStmtsValid_lockstep_complete hRef hP.2 hNoEscRest hSt₁ hEnvAfter hEvRestEr
          have hRestOpt := evalStmtsValid_env_congr_mentions hP.2
            (fun v hv => (eraseVars_eq_of_not_mentions_list hNoARest v hv).symm) hRestOptEr
          have hExtAll : PhiExt stOpt.heap stOrig.heap
              (fun id => if id == idA then some idB else φ id) φ₂ := by
            refine ⟨hExt₂.1, fun id1 id2 h2 => ?_⟩
            rcases hExt₂.2 id1 id2 h2 with hOld | ⟨hGe1, hGe2⟩
            · exact Or.inl hOld
            · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Opt) hGe1,
                Nat.le_trans (heapMetaPreserved_length_le hM1Orig) hGe2⟩
          exact ⟨φ₂, mask₁, stOpt', .cons_ok hCallOpt hRestOpt, hSt₂, hMask₁, hExtAll,
            heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
        · split at hChk
          · rename_i hNMB
            simp only [Bool.not_eq_true'] at hNMB
            exact hBeforeCase hNMB hChk
          · cases hChk
      | nop | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | block _ | loop _ _ _ _ _
      | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _
      | cropBuffer _ _ _ _ | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _
      | sliceDim _ _ _ _ _ | transpose _ _ _ _ | async _ _ _ | check _ =>
        dsimp only at hChk
        split at hChk
        · rename_i hNMB
          simp only [Bool.not_eq_true'] at hNMB
          exact hBeforeCase hNMB hChk
        · cases hChk

/-! #### 4.4 Wrapper Traversal (`checkBodyBForInPlace`) & Target Search (`tryAliasTarget`) -/

theorem eraseVars_set_of_not_mem {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal}
    (h : sym ∉ ws) :
    eraseVars ws (env.set sym rv) = (eraseVars ws env).set sym rv := by
  funext v
  by_cases hvs : v = sym
  · subst v; rw [eraseVars_eq_self h, Env.set_same, Env.set_same]
  · rw [Env.set_ne _ _ hvs]
    by_cases hmem : v ∈ ws
    · rw [eraseVars_eq_none hmem, eraseVars_eq_none hmem]
    · rw [eraseVars_eq_self hmem, eraseVars_eq_self hmem, Env.set_ne _ _ hvs]

theorem eraseVars_set_of_mem_cons {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal} :
    eraseVars (sym :: ws.filter (· != sym)) (env.set sym rv) = eraseVars (sym :: ws) env := by
  funext v
  by_cases hvs : v = sym
  · subst v
    rw [eraseVars_eq_none List.mem_cons_self, eraseVars_eq_none List.mem_cons_self]
  · by_cases hmem : v ∈ ws
    · have hm1 : v ∈ sym :: ws.filter (· != sym) :=
        List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hmem, bne_iff_ne.mpr hvs⟩)
      have hm2 : v ∈ sym :: ws := List.mem_cons_of_mem _ hmem
      rw [eraseVars_eq_none hm1, eraseVars_eq_none hm2]
    · have hm1 : v ∉ sym :: ws.filter (· != sym) := fun hm => by
        rcases List.mem_cons.mp hm with rfl | hf
        · exact hvs rfl
        · exact hmem (List.mem_filter.mp hf).1
      have hm2 : v ∉ sym :: ws := fun hm => by
        rcases List.mem_cons.mp hm with rfl | hr
        · exact hvs rfl
        · exact hmem hr
      rw [eraseVars_eq_self hm1, eraseVars_eq_self hm2, Env.set_ne _ _ hvs]

theorem envRel_erase_cons {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap}
    {envOpt envOrig : Env} {ws : List Var} (sym : Var)
    (hE : EnvRel n₀ φ mask tracked hOpt (eraseVars ws envOpt) (eraseVars ws envOrig)) :
    EnvRel n₀ φ mask tracked hOpt (eraseVars (sym :: ws) envOpt) (eraseVars (sym :: ws) envOrig) where
  val_rel := fun v => by
    by_cases hvs : v = sym
    · subst v; rw [eraseVars_eq_none List.mem_cons_self, eraseVars_eq_none List.mem_cons_self]; trivial
    · by_cases hm : v ∈ ws
      · rw [eraseVars_eq_none (List.mem_cons_of_mem _ hm), eraseVars_eq_none (List.mem_cons_of_mem _ hm)]; trivial
      · have hNot : v ∉ sym :: ws := fun h => (List.mem_cons.mp h).elim hvs hm
        rw [eraseVars_eq_self hNot, eraseVars_eq_self hNot]
        have hv := hE.val_rel v
        rw [eraseVars_eq_self hm, eraseVars_eq_self hm] at hv
        exact hv
  mask_ok := fun v b hv => by
    by_cases hmem : v ∈ sym :: ws
    · rw [eraseVars_eq_none hmem] at hv; cases hv
    · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
      rw [eraseVars_eq_self hmem] at hv
      exact hE.mask_ok v b (by rw [eraseVars_eq_self hNot]; exact hv)
  tracked_ok := fun v rv hv hNotTr => by
    by_cases hmem : v ∈ sym :: ws
    · rw [eraseVars_eq_none hmem] at hv; cases hv
    · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
      rw [eraseVars_eq_self hmem] at hv
      exact hE.tracked_ok v rv (by rw [eraseVars_eq_self hNot]; exact hv) hNotTr
  range_ok := fun v b hv => by
    by_cases hmem : v ∈ sym :: ws
    · rw [eraseVars_eq_none hmem] at hv; cases hv
    · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
      rw [eraseVars_eq_self hmem] at hv
      exact hE.range_ok v b (by rw [eraseVars_eq_self hNot]; exact hv)
  init_live := fun v rv id a hv hHas hLt hG => by
    by_cases hmem : v ∈ sym :: ws
    · rw [eraseVars_eq_none hmem] at hv; cases hv
    · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
      rw [eraseVars_eq_self hmem] at hv
      exact hE.init_live v rv id a (by rw [eraseVars_eq_self hNot]; exact hv) hHas hLt hG

theorem evalLetExprBindings_eraseVars (fnEnv : PureExprEnv) (td : TaskId → Bool) (ws : List Var) :
    ∀ (lets : List (Var × Expr)) (env env' : Env) (st st' : RuntimeState),
      lets.any (fun p => varIn ws p.1) = false →
      exprLetsMentionsAny ws lets = false →
      evalLetExprBindings fnEnv td env st lets = .ok (env', st') →
      evalLetExprBindings fnEnv td (eraseVars ws env) st lets = .ok (eraseVars ws env', st')
  | [], env, env', st, st', _, _, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    simp [evalLetExprBindings]
  | (w, e) :: rest, env, env', st, st', hNoW, hNoM, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff] at hNoW
    have hwNot : w ∉ ws := varIn_eq_false.mp hNoW.1
    have hAgE : ∀ v, exprMentionsVar v e = true → env v = eraseVars ws env v := by
      intro v hv
      have hvNot : v ∉ ws := by
        intro hmem; unfold exprLetsMentionsAny at hNoM
        have hT : ws.any (fun u => exprMentionsVarLets u ((w, e) :: rest)) = true :=
          List.any_eq_true.mpr ⟨v, hmem, by simp [exprMentionsVarLets, hv]⟩
        rw [hT] at hNoM; cases hNoM
      exact (eraseVars_eq_self hvNot).symm
    have hNoMRest : exprLetsMentionsAny ws rest = false := by
      unfold exprLetsMentionsAny at hNoM ⊢
      rw [List.any_eq_false] at hNoM ⊢
      intro u hu hm
      exact hNoM u hu (by simp [exprMentionsVarLets, hm])
    simp only [evalLetExprBindings, bind, Except.bind] at h ⊢
    rw [evalExpr_env_congr_mentions fnEnv td e env (eraseVars ws env) st hAgE] at h
    cases he : evalExpr fnEnv td (eraseVars ws env) st e with
    | error _ => rw [he] at h; cases h
    | ok p =>
      rcases p with ⟨val, st1⟩
      rw [he] at h; dsimp only at h ⊢
      rw [← eraseVars_set_of_not_mem hwNot]
      exact evalLetExprBindings_eraseVars fnEnv td ws rest (env.set w val) env' st1 st' hNoW.2 hNoMRest h

theorem evalLetExprBindings_preserves_unmentioned (fnEnv : PureExprEnv) (td : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (env env' : Env) (st st' : RuntimeState) (v : Var),
      lets.any (fun p => p.1 == v) = false →
      evalLetExprBindings fnEnv td env st lets = .ok (env', st') →
      env' v = env v
  | [], env, env', _, _, v, _, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rw [h.1]
  | (w, e) :: rest, env, env', st, st', v, hNB, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNB
    simp only [evalLetExprBindings, bind, Except.bind] at h
    cases he : evalExpr fnEnv td env st e with
    | error _ => rw [he] at h; cases h
    | ok p =>
      rcases p with ⟨val, st1⟩
      rw [he] at h; dsimp only at h
      rw [evalLetExprBindings_preserves_unmentioned fnEnv td rest (env.set w val) env' st1 st' v hNB.2 h,
          Env.set_ne _ _ (Ne.symm hNB.1)]

theorem lookupBuf_eq_env {env : Env} {v : Var} {b : BufferVal} (h : env.lookupBuf v = some b) :
    env v = some (.buf b) := by
  unfold Env.lookupBuf at h
  cases hv : env v with
  | none => rw [hv] at h; cases h
  | some rv =>
    rw [hv, Option.bind_some] at h
    cases rv <;> simp [RuntimeVal.asBuf?] at h
    subst b; rfl

theorem phase1Inv_set_view {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig srcOpt srcOrig bOpt bOrig : BufferVal}
    {aliasesA aliasesB : List Var} {sym src : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSrcNotB : src ∉ aliasesB) (hSymNotB : sym ∉ aliasesB)
    (hLOpt : envOpt.lookupBuf src = some srcOpt)
    (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig)
    (hBkOpt : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hBkOrig : ∀ id, bOrig.backing = .alloc id → srcOrig.backing = .alloc id)
    (hRange : BufCoordMapInRange bOpt)
    (hAcond : varIn aliasesA src = false → sym ∉ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig
      (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA)
      aliasesB φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) where
  st_rel := hInv.st_rel
  n0_le_idA := hInv.n0_le_idA
  n0_le_idB := hInv.n0_le_idB
  phi_idA := hInv.phi_idA
  idB_lt := hInv.idB_lt
  idB_fresh_range := hInv.idB_fresh_range
  compat_AB := hInv.compat_AB
  bufB_opt_bk := hInv.bufB_opt_bk
  bufB_orig_bk := hInv.bufB_orig_bk
  bufB_meta := hInv.bufB_meta
  bufB_range := hInv.bufB_range
  bufB_nb := hInv.bufB_nb
  disj_AB := fun v hv => by
    split at hv
    · rcases List.mem_cons.mp hv with rfl | hf
      · exact hSymNotB
      · exact hInv.disj_AB v (List.mem_filter.mp hf).1
    · exact hInv.disj_AB v hv
  aliasesB_eq := fun v hv => by
    have hNe : v ≠ sym := fun hEq => hSymNotB (hEq ▸ hv)
    rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
    exact hInv.aliasesB_eq v hv
  env_noB_rel := by
    rw [eraseVars_set_of_not_mem hSymNotB, eraseVars_set_of_not_mem hSymNotB]
    have hLR := envRel_lookupBuf hInv.env_noB_rel src
    have h1 : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
      unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
    have h2 : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
      unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
    rw [h1, h2] at hLR
    have hSet := envRel_set_buf_unmasked hInv.env_noB_rel sym hRel (fun _ _ _ => trivial) hRange
      (fun id a hBk hLt hG => hLR.2.2.2 id a (hBkOpt id hBk) hLt hG)
    simpa using hSet
  idA_tracked := fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v
      rw [Env.set_same, Option.some.injEq] at hv; subst rv
      have hSrcA : src ∈ aliasesA :=
        (hInv.idA_tracked src (.buf srcOpt) (lookupBuf_eq_env hLOpt) (hBkOpt idA hHas)).elim
          (fun h => h) (fun h => absurd h hSrcNotB)
      left; simp [varIn_eq_true.mpr hSrcA]
    · rw [Env.set_ne _ _ hvs] at hv
      rcases hInv.idA_tracked v rv hv hHas with hInA | hInB
      · left; split
        · exact List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hInA, bne_iff_ne.mpr hvs⟩)
        · exact hInA
      · exact Or.inr hInB
  idB_absent := fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v
      rw [Env.set_same, Option.some.injEq] at hv; subst rv
      have hSrcB := hInv.idB_absent src (.buf srcOrig) (lookupBuf_eq_env hLOrig) (hBkOrig idB hHas)
      exact absurd hSrcB hSrcNotB
    · rw [Env.set_ne _ _ hvs] at hv
      exact hInv.idB_absent v rv hv hHas

theorem phase1Inv_cloneB {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} {sym : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSymNotA : sym ∉ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA (sym :: aliasesB.filter (· != sym))
      φ stOpt stOrig (envOpt.set sym (.buf bufBOpt)) (envOrig.set sym (.buf bufBOrig)) where
  st_rel := hInv.st_rel
  n0_le_idA := hInv.n0_le_idA
  n0_le_idB := hInv.n0_le_idB
  phi_idA := hInv.phi_idA
  idB_lt := hInv.idB_lt
  idB_fresh_range := hInv.idB_fresh_range
  compat_AB := hInv.compat_AB
  bufB_opt_bk := hInv.bufB_opt_bk
  bufB_orig_bk := hInv.bufB_orig_bk
  bufB_meta := hInv.bufB_meta
  bufB_range := hInv.bufB_range
  bufB_nb := hInv.bufB_nb
  disj_AB := fun v hv hm => by
    rcases List.mem_cons.mp hm with rfl | hf
    · exact hSymNotA hv
    · exact hInv.disj_AB v hv (List.mem_filter.mp hf).1
  aliasesB_eq := fun v hv => by
    by_cases hvs : v = sym
    · subst v; simp [Env.set_same]
    · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
      rcases List.mem_cons.mp hv with rfl | hf
      · exact absurd rfl hvs
      · exact hInv.aliasesB_eq v (List.mem_filter.mp hf).1
  env_noB_rel := by
    rw [eraseVars_set_of_mem_cons, eraseVars_set_of_mem_cons]
    exact envRel_erase_cons sym hInv.env_noB_rel
  idA_tracked := fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v; exact Or.inr List.mem_cons_self
    · rw [Env.set_ne _ _ hvs] at hv
      rcases hInv.idA_tracked v rv hv hHas with hInA | hInB
      · exact Or.inl hInA
      · exact Or.inr (List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hInB, bne_iff_ne.mpr hvs⟩))
  idB_absent := fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v; exact List.mem_cons_self
    · rw [Env.set_ne _ _ hvs] at hv
      exact List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hInv.idB_absent v rv hv hHas, bne_iff_ne.mpr hvs⟩)

theorem phase1Inv_alloc {n₀ : Nat} {idA idAOrig idB idNew idNewOrig : AllocId}
    {bufBOpt bufBOrig bNewOpt bNewOrig : BufferVal}
    {aliasesA aliasesB : List Var} {sym : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {hNewOpt hNewOrig : Heap} {envOpt envOrig : Env}
    {dims : List DimVal} {esV : Int} {storage : MemoryType}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (_hSymNotA : sym ∉ aliasesA) (hSymNotB : sym ∉ aliasesB)
    (hAllocOpt : stOpt.heap.alloc dims esV storage = (idNew, bNewOpt, hNewOpt))
    (hAllocOrig : stOrig.heap.alloc dims esV storage = (idNewOrig, bNewOrig, hNewOrig)) :
    let φ₁ : AllocId → Option AllocId := fun id => if id == idNew then some idNewOrig else φ id
    idNew ≠ idA ∧ idNewOrig ≠ idB ∧
    idNew.id = stOpt.heap.allocs.length ∧ idNewOrig.id = stOrig.heap.allocs.length ∧
    HeapMetaPreserved stOpt.heap hNewOpt ∧ HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ₁
      { stOpt with heap := hNewOpt } { stOrig with heap := hNewOrig }
      (envOpt.set sym (.buf bNewOpt)) (envOrig.set sym (.buf bNewOrig)) := by
  have hAS := heapRel_alloc_sync hInv.st_rel.1 dims esV storage
  rw [hAllocOpt, hAllocOrig] at hAS
  rcases hAS with ⟨hHAlloc, hExtAlloc, hMetaOpt, hMetaOrig, hBufRel, _⟩
  have hIdOptEq : idNew = ⟨stOpt.heap.allocs.length⟩ := by
    unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
  have hIdOrigEq : idNewOrig = ⟨stOrig.heap.allocs.length⟩ := by
    unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
  have hIdALt : idA.id < stOpt.heap.allocs.length := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
  have hNeA : idNew ≠ idA := by
    intro h; rw [h] at hIdOptEq; have hId := congrArg AllocId.id hIdOptEq; dsimp only at hId; omega
  have hNeB : idNewOrig ≠ idB := by
    intro h; rw [h] at hIdOrigEq; have hId := congrArg AllocId.id hIdOrigEq; dsimp only at hId; have := hInv.idB_lt; omega
  have hBkOpt : bNewOpt.backing = .alloc idNew := by
    unfold Heap.alloc at hAllocOpt
    have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1
    have h1 := (Prod.mk.inj hAllocOpt).1
    rw [← h2, ← h1]
  have hBkOrig : bNewOrig.backing = .alloc idNewOrig := by
    unfold Heap.alloc at hAllocOrig
    have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
    have h1 := (Prod.mk.inj hAllocOrig).1
    rw [← h2, ← h1]
  have hRange : BufCoordMapInRange bNewOpt := by
    have h := bufCoordMapInRange_alloc stOpt.heap dims esV storage
    rw [hAllocOpt] at h; exact h
  have hN0LeNew : n₀ ≤ idNew.id := by rw [hIdOptEq]; exact hInv.st_rel.1.n0_le_opt
  dsimp only
  refine ⟨hNeA, hNeB, by rw [hIdOptEq], by rw [hIdOrigEq], hMetaOpt, hMetaOrig, ?_⟩
  exact {
    st_rel := ⟨hHAlloc, hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩
    n0_le_idA := hInv.n0_le_idA
    n0_le_idB := hInv.n0_le_idB
    phi_idA := by simp [beq_false_of_ne (Ne.symm hNeA), hInv.phi_idA]
    idB_lt := Nat.lt_of_lt_of_le hInv.idB_lt (heapMetaPreserved_length_le hMetaOrig)
    idB_fresh_range := fun i1 hEq => by
      by_cases hi : i1 = idNew
      · subst i1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hEq
        exact hNeB hEq
      · simp only [beq_false_of_ne hi, Bool.false_eq_true, ↓reduceIte] at hEq
        exact hInv.idB_fresh_range i1 hEq
    compat_AB := by
      obtain ⟨aA, aB, hGA, hGB, hAlA, hAlB, hComp⟩ := hInv.compat_AB
      obtain ⟨aA', hGA', hDA, hEA, hSA, hAlA'⟩ := hMetaOpt idA aA hGA
      obtain ⟨aB', hGB', hDB, hEB, hSB, hAlB'⟩ := hMetaOrig idB aB hGB
      refine ⟨aA', aB', hGA', hGB', hAlA'.trans hAlA, hAlB'.trans hAlB, ?_⟩
      exact ⟨by rw [hEA, hEB]; exact hComp.1, by rw [hSA, hSB]; exact hComp.2.1,
        by rw [hAlA', hAlB']; exact hComp.2.2.1, by rw [hDA, hDB]; exact hComp.2.2.2⟩
    bufB_opt_bk := hInv.bufB_opt_bk
    bufB_orig_bk := hInv.bufB_orig_bk
    bufB_meta := hInv.bufB_meta
    bufB_range := hInv.bufB_range
    bufB_nb := hInv.bufB_nb
    disj_AB := hInv.disj_AB
    aliasesB_eq := fun v hv => by
      have hNe : v ≠ sym := fun hEq => hSymNotB (hEq ▸ hv)
      rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
      exact hInv.aliasesB_eq v hv
    env_noB_rel := by
      rw [eraseVars_set_of_not_mem hSymNotB, eraseVars_set_of_not_mem hSymNotB]
      have hStep := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh
        hExtAlloc hMetaOpt hInv.env_noB_rel
      have hSet := envRel_set_buf_unmasked hStep sym hBufRel (fun _ _ _ => trivial) hRange
        (fun id _ hBk hLt _ => by rw [hBkOpt, BufBacking.alloc.injEq] at hBk; subst id; omega)
      simpa using hSet
    idA_tracked := fun v rv hv hHas => by
      by_cases hvs : v = sym
      · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
        simp only [ValHasAllocId, hBkOpt, BufBacking.alloc.injEq] at hHas
        exact absurd hHas hNeA
      · rw [Env.set_ne _ _ hvs] at hv
        exact hInv.idA_tracked v rv hv hHas
    idB_absent := fun v rv hv hHas => by
      by_cases hvs : v = sym
      · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
        simp only [ValHasAllocId, hBkOrig, BufBacking.alloc.injEq] at hHas
        exact absurd hHas hNeB
      · rw [Env.set_ne _ _ hvs] at hv
        exact hInv.idB_absent v rv hv hHas
  }

theorem checkBodyBForInPlace_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} :
    ∀ {bodyB : Stmt} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq bodyB = true →
      AllCallsInSpec spec bodyB →
      checkBodyBForInPlace aliasesA aliasesB bodyB = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt bodyB (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOrig' : RuntimeState),
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig bodyB (.ok stOrig') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .callStmt opId inSyms outSyms scalars attrs, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_call] at hP
    unfold checkBodyBForInPlace at hChk
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    obtain ⟨maskOut, stOrig', hCallOrig, hSt', hMask', _, hM1, hM2⟩ :=
      phase1_call_sound hRef hInv hP hCalls hChk.1 hChk.2 hEv
    exact ⟨fun id => if id == idA then some idB else φ id, maskOut, stOrig', hCallOrig, hSt', hMask',
      phiExt_refl _ _ _, hM1, hM2⟩
  | .block stmts, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_block] at hP
    rw [allCallsInSpec_block] at hCalls
    unfold checkBodyBForInPlace at hChk
    cases hEv with
    | block hEvS =>
      obtain ⟨φ', mask', stOrig', hOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
        checkStmtsForInPlace_sound_to_spec hRef hP hCalls hChk hInv hEvS
      exact ⟨φ', mask', stOrig', .block hOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .allocate sym storage es dims body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_allocate] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hEsNB⟩, hDimsNB⟩, hChkBody⟩
    have hSymNotA' := varIn_eq_false.mp hSymNotA
    have hSymNotB' := varIn_eq_false.mp hSymNotB
    generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
    cases hEv with
    | allocate_fail _ _ _ => cases hOutEq
    | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
      rename_i st1Opt st2Opt esV rawDims idNew bNewOpt hNewOpt outBody
      cases outBody with
      | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok stBodyOpt =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
        subst stOpt'
        have hAgEs : ∀ v, exprMentionsVar v es = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
          intro v hv env
          have hvNot : v ∉ aliasesB := fun hm => by
            unfold exprMentionsAnyVar at hEsNB
            have : aliasesB.any (fun w => exprMentionsVar w es) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hEsNB; cases hEsNB
          exact (eraseVars_eq_self hvNot).symm
        have hAgDims : ∀ v, dims.any (dimExprMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
          intro v hv env
          have hvNot : v ∉ aliasesB := fun hm => by
            rw [List.any_eq_true] at hv
            rcases hv with ⟨de, hde, hdv⟩
            have hT : dims.any (dimExprMentionsAny aliasesB) = true :=
              List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
            rw [hT] at hDimsNB; cases hDimsNB
          exact (eraseVars_eq_self hvNot).symm
        rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgEs v hv envOpt)] at hEsOpt
        have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_noB_rel.val_rel
        rw [hEsOpt] at hEsR
        cases hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig es with
        | error _ => rw [hEsOrig] at hEsR; cases hEsR
        | ok pEs =>
          rcases pEs with ⟨esOrig, st1Orig⟩
          rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
          rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgEs v hv envOrig)] at hEsOrig
          rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (fun v hv => hAgDims v hv envOpt)] at hDimsOpt
          have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
            (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_noB_rel.val_rel
          rw [hDimsOpt] at hDR
          cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig dims 1 DimVal.unfolded with
          | error _ => rw [hDOrig] at hDR; cases hDR
          | ok pD =>
            rcases pD with ⟨dimsOrig, st2Orig⟩
            rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst rawDims
            rw [← evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (fun v hv => hAgDims v hv envOrig)] at hDOrig
            rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storage with ⟨idNewOrig, bNewOrig, hNewOrig⟩
            obtain ⟨hNeA, _, hIdNewEq, hIdOrigEq, hM1Alloc, hM2Alloc, hInv1⟩ :=
              phase1Inv_alloc hInv hSymNotA' hSymNotB' hAllocOpt hAllocOrig
            obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
              checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
            have hφNew : φ' idNew = some idNewOrig :=
              hExtBody.1 idNew idNewOrig (by dsimp only; simp [beq_false_of_ne hNeA])
            have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφNew (by rw [hIdNewEq]; exact hInv.st_rel.1.n0_le_opt)
            have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
            have hM1All : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idNew) :=
              heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (by rw [hIdNewEq])
            have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idNewOrig) :=
              heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (by rw [hIdOrigEq])
            have hExtAll : PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' := by
              refine ⟨fun id1 id2 h1 => ?_, fun id1 id2 h2 => ?_⟩
              · by_cases hA : id1 = idA
                · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2
                  exact hExtBody.1 idA idB (by simp)
                · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1
                  have hLt := (hInv.st_rel.1.dom_lt id1 id2 h1).1
                  have hNeNew : id1 ≠ idNew := by intro h; rw [h, hIdNewEq] at hLt; omega
                  exact hExtBody.1 id1 id2 (by dsimp only; simp [beq_false_of_ne hA, beq_false_of_ne hNeNew, h1])
              · rcases hExtBody.2 id1 id2 h2 with hOld | ⟨hGe1, hGe2⟩
                · by_cases hA : id1 = idA
                  · subst id1; exact Or.inl (by simpa using hOld)
                  · dsimp only at hOld
                    simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hOld
                    by_cases hN : id1 = idNew
                    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hOld; subst id2
                      exact Or.inr ⟨by rw [hIdNewEq], by rw [hIdOrigEq]⟩
                    · simp only [beq_false_of_ne hN, Bool.false_eq_true, ↓reduceIte] at hOld
                      exact Or.inl (by simp [beq_false_of_ne hA, hOld])
                · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1,
                    Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩
            refine ⟨φ', mask', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idNewOrig }, ?_,
              ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩, hMask', hExtAll, hM1All, hM2All⟩
            exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
              (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig)
              hEsGe hDimsOk hAllocOrig hBodyOrig
  | .makeBuffer sym baseE? esE? dims body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_makeBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hBaseNB⟩, hEsNB⟩, hDimsNB⟩, hBaseNA⟩, hChkBody⟩
    have hSymNotA' := varIn_eq_false.mp hSymNotA
    have hSymNotB' := varIn_eq_false.mp hSymNotB
    cases hEv with
    | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
      rename_i st1Opt st2Opt st3Opt esV baseOpt? rawDims bufOpt
      have hAgOpt : ∀ (e? : Option Expr), optExprMentionsAny aliasesB e? = false →
          ∀ v, (match e? with | some e => exprMentionsVar v e | none => false) = true →
            ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro e? hNB v hv env
        cases e? with
        | none => cases hv
        | some e =>
          have hvNot : v ∉ aliasesB := fun hm => by
            simp only [optExprMentionsAny, exprMentionsAnyVar] at hNB
            have : aliasesB.any (fun w => exprMentionsVar w e) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hNB; cases hNB
          exact (eraseVars_eq_self hvNot).symm
      have hAgDims : ∀ v, dims.any (dimExprMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
          have : dims.any (dimExprMentionsAny aliasesB) = true :=
            List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
          rw [this] at hDimsNB; cases hDimsNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 0 (fun v hv => hAgOpt esE? hEsNB v hv envOpt)] at hEsOpt
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_noB_rel.val_rel
      rw [hEsOpt] at hEsR
      cases hEsOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig esE? 0 with
      | error _ => rw [hEsOrig] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOrig, st1Orig⟩
        rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
        rw [← evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 0 (fun v hv => hAgOpt esE? hEsNB v hv envOrig)] at hEsOrig
        have hBaseOptEr : OptBaseEval rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt st2Opt baseE? baseOpt? := by
          cases baseE? with
          | none => exact hBaseOpt
          | some be =>
            rcases hBaseOpt with ⟨bv, hbv, hEq⟩
            exact ⟨bv, by rw [← evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be envOpt (eraseVars aliasesB envOpt) stOpt
              (fun v hv => hAgOpt (some be) hBaseNB v hv envOpt)]; exact hbv, hEq⟩
        obtain ⟨baseOrig?, hSt2Eq, hBaseOrigEr, hBaseRel, hBaseProps⟩ :=
          basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_noB_rel baseE? baseOpt?
            hP.1.1.1 (by cases baseE? <;> rfl) hBaseOptEr
        subst st2Opt
        have hBaseOrig : OptBaseEval rtEnv.exprFns (fun _ => true) envOrig stOrig stOrig baseE? baseOrig? := by
          cases baseE? with
          | none => exact hBaseOrigEr
          | some be =>
            rcases hBaseOrigEr with ⟨bv, hbv, hEq⟩
            exact ⟨bv, by rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be envOrig (eraseVars aliasesB envOrig) stOrig
              (fun v hv => hAgOpt (some be) hBaseNB v hv envOrig)]; exact hbv, hEq⟩
        rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (fun v hv => hAgDims v hv envOpt)] at hDimsOpt
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_noB_rel.val_rel
        rw [hDimsOpt] at hDR
        cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig dims 1 DimVal.unfolded with
        | error _ => rw [hDOrig] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOrig, st3Orig⟩
          rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst rawDims
          rw [← evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (fun v hv => hAgDims v hv envOrig)] at hDOrig
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esOrig dimsOrig (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOpt] at hMR
          cases hBuildOrig : buildMakeBufferVal baseOrig? esOrig dimsOrig with
          | error _ => rw [hBuildOrig] at hMR; cases hMR
          | ok bufOrig =>
            rw [hBuildOrig] at hMR
            have hValOrig : bufOrig.validate = true := by
              unfold BufferVal.validate at hValOpt ⊢; rw [← hMR.1, ← hMR.2.1]; exact hValOpt
            have hNoIdA : ¬ ValHasAllocId idA (.buf bufOpt) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOpt.1] at hp; cases hp
                | some be =>
                  rcases hBaseOpt with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idA rvu := by
                    intro u rvu hu hm hId
                    rcases hInv.idA_tracked u rvu hu hId with hInA | hInB
                    · simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNA
                      have : aliasesA.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                      rw [this] at hBaseNA; cases hBaseNA
                    · simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNB
                      have : aliasesB.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                      rw [this] at hBaseNB; cases hBaseNB
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idA be envOpt stOpt stOpt
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hNoIdB : ¬ ValHasAllocId idB (.buf bufOrig) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOrig with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOrig.1] at hp; cases hp
                | some be =>
                  rcases hBaseOrig with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOrig u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idB rvu := by
                    intro u rvu hu hm hId
                    have hInB := hInv.idB_absent u rvu hu hId
                    simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNB
                    have : aliasesB.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                    rw [this] at hBaseNB; cases hBaseNB
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idB be envOrig stOrig stOrig
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hInv1 : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
                (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := {
              st_rel := hInv.st_rel, n0_le_idA := hInv.n0_le_idA, n0_le_idB := hInv.n0_le_idB
              phi_idA := hInv.phi_idA, idB_lt := hInv.idB_lt, idB_fresh_range := hInv.idB_fresh_range
              compat_AB := hInv.compat_AB, bufB_opt_bk := hInv.bufB_opt_bk, bufB_orig_bk := hInv.bufB_orig_bk
              bufB_meta := hInv.bufB_meta, bufB_range := hInv.bufB_range, bufB_nb := hInv.bufB_nb
              disj_AB := hInv.disj_AB
              aliasesB_eq := fun v hv => by
                have hNe : v ≠ sym := fun hEq => hSymNotB' (hEq ▸ hv)
                rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]; exact hInv.aliasesB_eq v hv
              env_noB_rel := by
                rw [eraseVars_set_of_not_mem hSymNotB', eraseVars_set_of_not_mem hSymNotB']
                have hSet := envRel_set_buf_unmasked hInv.env_noB_rel sym hMR (fun _ _ _ => trivial)
                  (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                    rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                    · rw [hN] at hBk; cases hBk
                    · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
                simpa using hSet
              idA_tracked := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA
                · rw [Env.set_ne _ _ hvs] at hv; exact hInv.idA_tracked v rv hv hHas
              idB_absent := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdB
                · rw [Env.set_ne _ _ hvs] at hv; exact hInv.idB_absent v rv hv hHas
            }
            obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
              checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
            have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
            refine ⟨φ', mask', stOrig',
              .makeBuffer_ok (by rw [hFn]; exact hEsOrig) ?_ (by rw [hFn]; exact hDOrig) hBuildOrig hValOrig hBodyOrig,
              hSt', hMask', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOrig
            | some be => rcases hBaseOrig with ⟨bv, hbv, hEq⟩; exact ⟨bv, by rw [hFn]; exact hbv, hEq⟩
  | .cloneBuffer sym src body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    rw [allCallsInSpec_cloneBuffer] at hCalls
    cases hEv with
    | cloneBuffer hLOpt hBodyOpt =>
      rename_i srcOpt
      unfold checkBodyBForInPlace at hChk
      by_cases hSrcA : varIn aliasesA src = true
      · simp only [hSrcA, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
        have hSrcNotB : src ∉ aliasesB := hInv.disj_AB src (varIn_eq_true.mp hSrcA)
        have hSymNotB : sym ∉ aliasesB := varIn_eq_false.mp hChk.1
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR; cases hLR
        | some srcOrig =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_clone hLR.1)
            (fun _ h => h) (fun _ h => h) hLR.2.2.1 (fun hF => by rw [hSrcA] at hF; cases hF)
          simp only [hSrcA, ↓reduceIte] at hInv1
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChk.2 hInv1 hBodyOpt
          exact ⟨φ', mask', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
      · have hSrcAF : varIn aliasesA src = false := Bool.eq_false_iff.mpr hSrcA
        simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte] at hChk
        by_cases hSrcB : varIn aliasesB src = true
        · simp only [hSrcB, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
          have hSymNotA : sym ∉ aliasesA := varIn_eq_false.mp hChk.1
          obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq src (varIn_eq_true.mp hSrcB)
          have hSrcEq : srcOpt = bufBOpt := Option.some.inj (hLOpt.symm.trans (by simp [Env.lookupBuf, hE1, RuntimeVal.asBuf?]))
          subst srcOpt
          have hLOrig : envOrig.lookupBuf src = some bufBOrig := by simp [Env.lookupBuf, hE2, RuntimeVal.asBuf?]
          have hInv1 := phase1Inv_cloneB hInv hSymNotA
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChk.2 hInv1 hBodyOpt
          exact ⟨φ', mask', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
        · have hSrcBF : varIn aliasesB src = false := Bool.eq_false_iff.mpr hSrcB
          simp only [hSrcBF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
          have hSrcNotB : src ∉ aliasesB := varIn_eq_false.mp hSrcBF
          have hSymNotA : sym ∉ aliasesA := varIn_eq_false.mp hChk.1.1
          have hSymNotB : sym ∉ aliasesB := varIn_eq_false.mp hChk.1.2
          have hLR := envRel_lookupBuf hInv.env_noB_rel src
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR
          cases hLOrig : envOrig.lookupBuf src with
          | none =>
            have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
            rw [hL2E] at hLR; cases hLR
          | some srcOrig =>
            have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
            rw [hL2E] at hLR
            have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_clone hLR.1)
              (fun _ h => h) (fun _ h => h) hLR.2.2.1 (fun _ => hSymNotA)
            simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte] at hInv1
            obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
              checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChk.2 hInv1 hBodyOpt
            exact ⟨φ', mask', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | cropBuffer hLOpt hBndOpt hBodyOpt =>
      rename_i st1Opt srcOpt evBnds
      have hAgBnd : ∀ v, bounds.any (intervalMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          rw [List.any_eq_true] at hv; rcases hv with ⟨iv, hiv, hvv⟩
          have : bounds.any (intervalMentionsAny aliasesB) = true :=
            List.any_eq_true.mpr ⟨iv, hiv, List.any_eq_true.mpr ⟨v, hm, hvv⟩⟩
          rw [this] at hBndNB; cases hBndNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgBnd v hv envOpt)] at hBndOpt
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_noB_rel.val_rel
      rw [hBndOpt] at hBR
      cases hBndOrig : evalOptIntervalList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig bounds with
      | error _ => rw [hBndOrig] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOrig, st1Orig⟩
        rw [hBndOrig] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBnds
        rw [← evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgBnd v hv envOrig)] at hBndOrig
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR; cases hLR
        | some srcOrig =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBndsOrig)
            (fun id hBk => (backing_of_cropBuffer srcOpt evBndsOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_cropBuffer srcOrig evBndsOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropBuffer hLR.2.2.1 evBndsOrig) hAcond
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', mask', stOrig', .cropBuffer hLOrig (by rw [hFn]; exact hBndOrig) hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | cropDim hLOpt hIvOpt hBodyOpt =>
      rename_i st1Opt srcOpt ivV
      have hAgIv : ∀ v, intervalMentionsVar v bounds = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold intervalMentionsAny at hBndNB
          have : aliasesB.any (fun w => intervalMentionsVar w bounds) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hBndNB; cases hBndNB
        exact (eraseVars_eq_self hvNot).symm
      have hLR := envRel_lookupBuf hInv.env_noB_rel src
      have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
      rw [hL1E] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none =>
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR; cases hLR
      | some srcOrig =>
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        rw [evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt _ (fun v hv => hAgIv v hv envOpt)] at hIvOpt
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig)
          (srcOpt.dim dim).bounds hP.1 hInv.env_noB_rel.val_rel
        rw [hIvOpt] at hIvR
        cases hIvOrig : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig bounds
            (srcOpt.dim dim).bounds with
        | error _ => rw [hIvOrig] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOrig, st1Orig⟩
          rw [hIvOrig] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivV
          rw [← evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig _ (fun v hv => hAgIv v hv envOrig), hDimEq] at hIvOrig
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivOrig.min ivOrig.max)
            (fun id hBk => (backing_of_cropDim srcOpt dim ivOrig.min ivOrig.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_cropDim srcOrig dim ivOrig.min ivOrig.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropDim hLR.2.2.1 dim ivOrig.min ivOrig.max) hAcond
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', mask', stOrig', .cropDim hLOrig (by rw [hFn]; exact hIvOrig) hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | sliceBuffer hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVals
      have hAgAt : ∀ v, exprMentionsVarOptList v atCoords = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold exprOptListMentionsAny at hAtNB
          have : aliasesB.any (fun w => exprMentionsVarOptList w atCoords) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hAtNB; cases hAtNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords envOpt (eraseVars aliasesB envOpt) stOpt
        (fun v hv => hAgAt v hv envOpt)] at hAtOpt
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords
        (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP.1 hInv.env_noB_rel.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalOptIntExprList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig atCoords with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVals
        rw [← evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords envOrig (eraseVars aliasesB envOrig) stOrig
          (fun v hv => hAgAt v hv envOrig)] at hAtOrig
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR; cases hLR
        | some srcOrig =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atOrig)
            (fun id hBk => (backing_of_sliceBuffer srcOpt atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_sliceBuffer srcOrig atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceBuffer hLR.2.2.1 atOrig) hAcond
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', mask', stOrig', .sliceBuffer hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | sliceDim hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVal
      have hAgAt : ∀ v, exprMentionsVar v atCoord = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold exprMentionsAnyVar at hAtNB
          have : aliasesB.any (fun w => exprMentionsVar w atCoord) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hAtNB; cases hAtNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgAt v hv envOpt)] at hAtOpt
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_noB_rel.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig atCoord with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVal
        rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgAt v hv envOrig)] at hAtOrig
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR; cases hLR
        | some srcOrig =>
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atOrig)
            (fun id hBk => (backing_of_sliceDim srcOpt dim atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_sliceDim srcOrig dim atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceDim hLR.2.2.1 dim atOrig) hAcond
          obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', mask', stOrig', .sliceDim hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .transpose sym src perm body, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    rw [allCallsInSpec_transpose] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨hSrcNB, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | transpose hLOpt hBodyOpt =>
      rename_i srcOpt
      have hLR := envRel_lookupBuf hInv.env_noB_rel src
      have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
      rw [hL1E] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none =>
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = none := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR; cases hLR
      | some srcOrig =>
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        have hSymNotB : sym ∉ aliasesB := by
          split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          · exact varIn_eq_false.mp hBranch.1
          · exact varIn_eq_false.mp hBranch.1.2
        have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
          simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          exact varIn_eq_false.mp hBranch.1.1
        have hChkBody : checkBodyBForInPlace
            (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
          split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
          · rename_i hF; simp only [hF]; exact hBranch.2
        have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_transpose hLR.1 perm)
          (fun _ h => h) (fun _ h => h) (bufCoordMapInRange_transpose srcOpt perm) hAcond
        obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
          checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChkBody hInv1 hBodyOpt
        exact ⟨φ', mask', stOrig', .transpose hLOrig hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩
  | .letStmt lets body isCl isCo maxS, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_let] at hCalls
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨hIsCl, hNoBound⟩, hNoMA⟩, hNoMB⟩, hChkBody⟩
    subst isCl
    have hNoBoundB : lets.any (fun p => varIn aliasesB p.1) = false := by
      rw [List.any_eq_false] at hNoBound ⊢
      intro p hp hB
      exact hNoBound p hp (by simp [hB])
    cases hEv with
    | let_stmt hLetsOpt hBodyOpt =>
      rename_i envOpt₁ st1Opt
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOpt
      have hLetsOptEr := evalLetExprBindings_eraseVars rtEnv.exprFns (fun _ => true) aliasesB lets
        envOpt envOpt₁ stOpt st1Opt hNoBoundB hNoMB hLetsOpt
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets
        (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP.1 hInv.env_noB_rel.val_rel
      rw [hLetsOptEr] at hLR
      cases hLetsOrigEr : evalLetExprBindings rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig lets with
      | error _ => rw [hLetsOrigEr] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨envOrigEr₁, st1Orig⟩
        rw [hLetsOrigEr] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hAgLetsOrig : ∀ v, exprMentionsVarLets v lets = true → eraseVars aliasesB envOrig v = envOrig v := by
          intro v hv
          have hvNot : v ∉ aliasesB := fun hm => by
            unfold exprLetsMentionsAny at hNoMB
            have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hNoMB; cases hNoMB
          exact eraseVars_eq_self hvNot
        obtain ⟨envOrig₁, hLetsOrig, _⟩ :=
          evalLetExprBindings_env_congr_full rtEnv.exprFns (fun _ => true) lets
            (eraseVars aliasesB envOrig) envOrig stOrig stOrig envOrigEr₁ hAgLetsOrig hLetsOrigEr
        have hLetsOrigEr2 := evalLetExprBindings_eraseVars rtEnv.exprFns (fun _ => true) aliasesB lets
          envOrig envOrig₁ stOrig stOrig hNoBoundB hNoMB hLetsOrig
        have hErEq : eraseVars aliasesB envOrig₁ = envOrigEr₁ := by
          have := hLetsOrigEr2.symm.trans hLetsOrigEr
          simp only [Except.ok.injEq, Prod.mk.injEq] at this; exact this.1
        have hEnvNoB1 := envRel_applyLetEnv false hP.1 (by rfl) hInv.env_noB_rel hLetsOptEr
          (hErEq ▸ hLetsOrigEr)
        simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hEnvNoB1
        have hNotBoundOfMemB : ∀ v ∈ aliasesB, lets.any (fun p => p.1 == v) = false := by
          intro v hv
          rw [List.any_eq_false] at hNoBound ⊢
          intro p hp hEq
          have hEq' : p.1 = v := beq_iff_eq.mp hEq
          exact hNoBound p hp (by simp [varIn_eq_true.mpr (hEq' ▸ hv)])
        have hInv1 : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt₁ envOrig₁ := {
          st_rel := hInv.st_rel, n0_le_idA := hInv.n0_le_idA, n0_le_idB := hInv.n0_le_idB
          phi_idA := hInv.phi_idA, idB_lt := hInv.idB_lt, idB_fresh_range := hInv.idB_fresh_range
          compat_AB := hInv.compat_AB, bufB_opt_bk := hInv.bufB_opt_bk, bufB_orig_bk := hInv.bufB_orig_bk
          bufB_meta := hInv.bufB_meta, bufB_range := hInv.bufB_range, bufB_nb := hInv.bufB_nb
          disj_AB := hInv.disj_AB
          aliasesB_eq := fun v hv => by
            have hNB := hNotBoundOfMemB v hv
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt v hNB hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig v hNB hLetsOrig]
            exact hInv.aliasesB_eq v hv
          env_noB_rel := hEnvNoB1
          idA_tracked := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idA rvu := by
              intro u rvu hu hm hId
              rcases hInv.idA_tracked u rvu hu hId with hInA | hInB
              · unfold exprLetsMentionsAny at hNoMA
                have : aliasesA.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                rw [this] at hNoMA; cases hNoMA
              · unfold exprLetsMentionsAny at hNoMB
                have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                rw [this] at hNoMB; cases hNoMB
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idA lets envOpt stOpt envOpt₁ stOpt hP.1 hNo hLetsOpt v rv hv with hN | ⟨_, hOld⟩
            · exact absurd hHas hN
            · exact hInv.idA_tracked v rv hOld hHas
          idB_absent := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOrig u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idB rvu := by
              intro u rvu hu hm hId
              have hInB := hInv.idB_absent u rvu hu hId
              unfold exprLetsMentionsAny at hNoMB
              have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
              rw [this] at hNoMB; cases hNoMB
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idB lets envOrig stOrig envOrig₁ stOrig hP.1 hNo hLetsOrig v rv hv with hN | ⟨_, hOld⟩
            · exact absurd hHas hN
            · exact hInv.idB_absent v rv hOld hHas
        }
        obtain ⟨φ', mask', stOrig', hBodyOrig, hSt', hMask', hExt, hM1, hM2⟩ :=
          checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', mask', stOrig', .let_stmt (by rw [hFn]; exact hLetsOrig) (by simpa [applyLetEnv] using hBodyOrig),
          hSt', hMask', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .check _, _, _, _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkBodyBForInPlace] at hChk

theorem checkBodyBForInPlace_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} :
    ∀ {bodyB : Stmt} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq bodyB = true →
      checkBodyBForInPlace aliasesA aliasesB bodyB = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig bodyB (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOpt' : RuntimeState),
        EvalStmtValid opEnv spec rtEnv envOpt stOpt bodyB (.ok stOpt') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .callStmt opId inSyms outSyms scalars attrs, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_call] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    obtain ⟨maskOut, stOpt', hCallOpt, hSt', hMask', _, hM1, hM2⟩ :=
      phase1_call_complete hRef hInv hP hChk.1 hChk.2 hEv
    exact ⟨fun id => if id == idA then some idB else φ id, maskOut, stOpt', hCallOpt, hSt', hMask',
      phiExt_refl _ _ _, hM1, hM2⟩
  | .block stmts, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_block] at hP
    unfold checkBodyBForInPlace at hChk
    cases hEv with
    | block hEvS =>
      obtain ⟨φ', mask', stOpt', hOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
        checkStmtsForInPlace_complete hRef hP hChk hInv hEvS
      exact ⟨φ', mask', stOpt', .block hOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .allocate sym storage es dims body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hEsNB⟩, hDimsNB⟩, hChkBody⟩
    have hSymNotA' := varIn_eq_false.mp hSymNotA
    have hSymNotB' := varIn_eq_false.mp hSymNotB
    generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
    cases hEv with
    | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
      rename_i st1Orig st2Orig esV rawDims idNewOrig bNewOrig hNewOrig outBody
      cases outBody with
      | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok stBodyOrig =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
        subst stOrig'
        have hAgEs : ∀ v, exprMentionsVar v es = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
          intro v hv env
          have hvNot : v ∉ aliasesB := fun hm => by
            unfold exprMentionsAnyVar at hEsNB
            have : aliasesB.any (fun w => exprMentionsVar w es) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hEsNB; cases hEsNB
          exact (eraseVars_eq_self hvNot).symm
        have hAgDims : ∀ v, dims.any (dimExprMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
          intro v hv env
          have hvNot : v ∉ aliasesB := fun hm => by
            rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
            have : dims.any (dimExprMentionsAny aliasesB) = true :=
              List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
            rw [this] at hDimsNB; cases hDimsNB
          exact (eraseVars_eq_self hvNot).symm
        rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgEs v hv envOrig)] at hEsOrig
        have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_noB_rel.val_rel
        rw [hEsOrig] at hEsR
        cases hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt es with
        | error _ => rw [hEsOpt] at hEsR; cases hEsR
        | ok pEs =>
          rcases pEs with ⟨esOpt, st1Opt⟩
          rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
          rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgEs v hv envOpt)] at hEsOpt
          rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (fun v hv => hAgDims v hv envOrig)] at hDimsOrig
          have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
            (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_noB_rel.val_rel
          rw [hDimsOrig] at hDR
          cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt dims 1 DimVal.unfolded with
          | error _ => rw [hDOpt] at hDR; cases hDR
          | ok pD =>
            rcases pD with ⟨dimsOpt, st2Opt⟩
            rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst dimsOpt
            rw [← evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (fun v hv => hAgDims v hv envOpt)] at hDOpt
            rcases hAllocOpt : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) esV storage with ⟨idNewOpt, bNewOpt, hNewOpt⟩
            obtain ⟨hNeA, _, hIdNewEq, hIdOrigEq, hM1Alloc, hM2Alloc, hInv1⟩ :=
              phase1Inv_alloc hInv hSymNotA' hSymNotB' hAllocOpt hAllocOrig
            obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
              checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
            have hφNew : φ' idNewOpt = some idNewOrig :=
              hExtBody.1 idNewOpt idNewOrig (by dsimp only; simp [beq_false_of_ne hNeA])
            have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφNew (by rw [hIdNewEq]; exact hInv.st_rel.1.n0_le_opt)
            have hM1All : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idNewOpt) :=
              heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (by rw [hIdNewEq])
            have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idNewOrig) :=
              heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (by rw [hIdOrigEq])
            have hExtAll : PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' := by
              refine ⟨fun id1 id2 h1 => ?_, fun id1 id2 h2 => ?_⟩
              · by_cases hA : id1 = idA
                · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2
                  exact hExtBody.1 idA idB (by simp)
                · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1
                  have hLt := (hInv.st_rel.1.dom_lt id1 id2 h1).1
                  have hNeNew : id1 ≠ idNewOpt := by intro h; rw [h, hIdNewEq] at hLt; omega
                  exact hExtBody.1 id1 id2 (by dsimp only; simp [beq_false_of_ne hA, beq_false_of_ne hNeNew, h1])
              · rcases hExtBody.2 id1 id2 h2 with hOld | ⟨hGe1, hGe2⟩
                · by_cases hA : id1 = idA
                  · subst id1; exact Or.inl (by simpa using hOld)
                  · dsimp only at hOld
                    simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hOld
                    by_cases hN : id1 = idNewOpt
                    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hOld; subst id2
                      exact Or.inr ⟨by rw [hIdNewEq], by rw [hIdOrigEq]⟩
                    · simp only [beq_false_of_ne hN, Bool.false_eq_true, ↓reduceIte] at hOld
                      exact Or.inl (by simp [beq_false_of_ne hA, hOld])
                · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1,
                    Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩
            refine ⟨φ', mask', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idNewOpt }, ?_,
              ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩, hMask', hExtAll, hM1All, hM2All⟩
            exact EvalStmtValid.allocate_ok hEsOpt hDOpt hEsGe hDimsOk hAllocOpt hBodyOpt
  | .makeBuffer sym baseE? esE? dims body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hBaseNB⟩, hEsNB⟩, hDimsNB⟩, hBaseNA⟩, hChkBody⟩
    have hSymNotA' := varIn_eq_false.mp hSymNotA
    have hSymNotB' := varIn_eq_false.mp hSymNotB
    cases hEv with
    | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
      rename_i st1Orig st2Orig st3Orig esV baseOrig? rawDims bufOrig
      have hAgOpt : ∀ (e? : Option Expr), optExprMentionsAny aliasesB e? = false →
          ∀ v, (match e? with | some e => exprMentionsVar v e | none => false) = true →
            ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro e? hNB v hv env
        cases e? with
        | none => cases hv
        | some e =>
          have hvNot : v ∉ aliasesB := fun hm => by
            simp only [optExprMentionsAny, exprMentionsAnyVar] at hNB
            have : aliasesB.any (fun w => exprMentionsVar w e) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hNB; cases hNB
          exact (eraseVars_eq_self hvNot).symm
      have hAgDims : ∀ v, dims.any (dimExprMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
          have : dims.any (dimExprMentionsAny aliasesB) = true :=
            List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
          rw [this] at hDimsNB; cases hDimsNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 0 (fun v hv => hAgOpt esE? hEsNB v hv envOrig)] at hEsOrig
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_noB_rel.val_rel
      rw [hEsOrig] at hEsR
      cases hEsOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt esE? 0 with
      | error _ => rw [hEsOpt] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOpt, st1Opt⟩
        rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
        rw [← evalOptIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 0 (fun v hv => hAgOpt esE? hEsNB v hv envOpt)] at hEsOpt
        have hBaseOrigEr : OptBaseEval rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOrig) stOrig st2Orig baseE? baseOrig? := by
          cases baseE? with
          | none => exact hBaseOrig
          | some be =>
            rcases hBaseOrig with ⟨bv, hbv, hEq⟩
            exact ⟨bv, by rw [← evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be envOrig (eraseVars aliasesB envOrig) stOrig
              (fun v hv => hAgOpt (some be) hBaseNB v hv envOrig)]; exact hbv, hEq⟩
        obtain ⟨baseOpt?, hSt2Eq, hBaseOptEr, hBaseRel, hBaseProps⟩ :=
          basePair_complete (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_noB_rel baseE? baseOrig?
            hP.1.1.1 (by cases baseE? <;> rfl) hBaseOrigEr
        subst st2Orig
        have hBaseOpt : OptBaseEval rtEnv.exprFns (fun _ => true) envOpt stOpt stOpt baseE? baseOpt? := by
          cases baseE? with
          | none => exact hBaseOptEr
          | some be =>
            rcases hBaseOptEr with ⟨bv, hbv, hEq⟩
            exact ⟨bv, by rw [evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) be envOpt (eraseVars aliasesB envOpt) stOpt
              (fun v hv => hAgOpt (some be) hBaseNB v hv envOpt)]; exact hbv, hEq⟩
        rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (fun v hv => hAgDims v hv envOrig)] at hDimsOrig
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_noB_rel.val_rel
        rw [hDimsOrig] at hDR
        cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt dims 1 DimVal.unfolded with
        | error _ => rw [hDOpt] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOpt, st3Opt⟩
          rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst dimsOpt
          rw [← evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (fun v hv => hAgDims v hv envOpt)] at hDOpt
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOrig] at hMR
          cases hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims with
          | error _ => rw [hBuildOpt] at hMR; cases hMR
          | ok bufOpt =>
            rw [hBuildOpt] at hMR
            have hValOpt : bufOpt.validate = true := by
              unfold BufferVal.validate at hValOrig ⊢; rw [hMR.1, hMR.2.1]; exact hValOrig
            have hNoIdA : ¬ ValHasAllocId idA (.buf bufOpt) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOpt.1] at hp; cases hp
                | some be =>
                  rcases hBaseOpt with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idA rvu := by
                    intro u rvu hu hm hId
                    rcases hInv.idA_tracked u rvu hu hId with hInA | hInB
                    · simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNA
                      have : aliasesA.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                      rw [this] at hBaseNA; cases hBaseNA
                    · simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNB
                      have : aliasesB.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                      rw [this] at hBaseNB; cases hBaseNB
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idA be envOpt stOpt stOpt
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hNoIdB : ¬ ValHasAllocId idB (.buf bufOrig) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOrig with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOrig.1] at hp; cases hp
                | some be =>
                  rcases hBaseOrig with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOrig u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idB rvu := by
                    intro u rvu hu hm hId
                    have hInB := hInv.idB_absent u rvu hu hId
                    simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNB
                    have : aliasesB.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                    rw [this] at hBaseNB; cases hBaseNB
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idB be envOrig stOrig stOrig
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hInv1 : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
                (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := {
              st_rel := hInv.st_rel, n0_le_idA := hInv.n0_le_idA, n0_le_idB := hInv.n0_le_idB
              phi_idA := hInv.phi_idA, idB_lt := hInv.idB_lt, idB_fresh_range := hInv.idB_fresh_range
              compat_AB := hInv.compat_AB, bufB_opt_bk := hInv.bufB_opt_bk, bufB_orig_bk := hInv.bufB_orig_bk
              bufB_meta := hInv.bufB_meta, bufB_range := hInv.bufB_range, bufB_nb := hInv.bufB_nb
              disj_AB := hInv.disj_AB
              aliasesB_eq := fun v hv => by
                have hNe : v ≠ sym := fun hEq => hSymNotB' (hEq ▸ hv)
                rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]; exact hInv.aliasesB_eq v hv
              env_noB_rel := by
                rw [eraseVars_set_of_not_mem hSymNotB', eraseVars_set_of_not_mem hSymNotB']
                have hSet := envRel_set_buf_unmasked hInv.env_noB_rel sym hMR (fun _ _ _ => trivial)
                  (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                    rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                    · rw [hN] at hBk; cases hBk
                    · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
                simpa using hSet
              idA_tracked := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA
                · rw [Env.set_ne _ _ hvs] at hv; exact hInv.idA_tracked v rv hv hHas
              idB_absent := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdB
                · rw [Env.set_ne _ _ hvs] at hv; exact hInv.idB_absent v rv hv hHas
            }
            obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
              checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
            refine ⟨φ', mask', stOpt', .makeBuffer_ok hEsOpt ?_ hDOpt hBuildOpt hValOpt hBodyOpt,
              hSt', hMask', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOpt
            | some be => exact hBaseOpt
  | .cloneBuffer sym src body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    cases hEv with
    | cloneBuffer hLOrig hBodyOrig =>
      rename_i srcOrig
      unfold checkBodyBForInPlace at hChk
      by_cases hSrcA : varIn aliasesA src = true
      · simp only [hSrcA, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
        have hSrcNotB : src ∉ aliasesB := hInv.disj_AB src (varIn_eq_true.mp hSrcA)
        have hSymNotB : sym ∉ aliasesB := varIn_eq_false.mp hChk.1
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR; cases hLR
        | some srcOpt =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_clone hLR.1)
            (fun _ h => h) (fun _ h => h) hLR.2.2.1 (fun hF => by rw [hSrcA] at hF; cases hF)
          simp only [hSrcA, ↓reduceIte] at hInv1
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP hChk.2 hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
      · have hSrcAF : varIn aliasesA src = false := Bool.eq_false_iff.mpr hSrcA
        simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte] at hChk
        by_cases hSrcB : varIn aliasesB src = true
        · simp only [hSrcB, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
          have hSymNotA : sym ∉ aliasesA := varIn_eq_false.mp hChk.1
          obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq src (varIn_eq_true.mp hSrcB)
          have hSrcEq : srcOrig = bufBOrig := Option.some.inj (hLOrig.symm.trans (by simp [Env.lookupBuf, hE2, RuntimeVal.asBuf?]))
          subst srcOrig
          have hLOpt : envOpt.lookupBuf src = some bufBOpt := by simp [Env.lookupBuf, hE1, RuntimeVal.asBuf?]
          have hInv1 := phase1Inv_cloneB hInv hSymNotA
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP hChk.2 hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
        · have hSrcBF : varIn aliasesB src = false := Bool.eq_false_iff.mpr hSrcB
          simp only [hSrcBF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
          have hSrcNotB : src ∉ aliasesB := varIn_eq_false.mp hSrcBF
          have hSymNotA : sym ∉ aliasesA := varIn_eq_false.mp hChk.1.1
          have hSymNotB : sym ∉ aliasesB := varIn_eq_false.mp hChk.1.2
          have hLR := envRel_lookupBuf hInv.env_noB_rel src
          have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
          rw [hL2E] at hLR
          cases hLOpt : envOpt.lookupBuf src with
          | none =>
            have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
            rw [hL1E] at hLR; cases hLR
          | some srcOpt =>
            have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
              unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
            rw [hL1E] at hLR
            have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_clone hLR.1)
              (fun _ h => h) (fun _ h => h) hLR.2.2.1 (fun _ => hSymNotA)
            simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte] at hInv1
            obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
              checkBodyBForInPlace_complete hRef hP hChk.2 hInv1 hBodyOrig
            exact ⟨φ', mask', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | cropBuffer hLOrig hBndOrig hBodyOrig =>
      rename_i st1Orig srcOrig evBnds
      have hAgBnd : ∀ v, bounds.any (intervalMentionsVar v) = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          rw [List.any_eq_true] at hv; rcases hv with ⟨iv, hiv, hvv⟩
          have : bounds.any (intervalMentionsAny aliasesB) = true :=
            List.any_eq_true.mpr ⟨iv, hiv, List.any_eq_true.mpr ⟨v, hm, hvv⟩⟩
          rw [this] at hBndNB; cases hBndNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgBnd v hv envOrig)] at hBndOrig
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_noB_rel.val_rel
      rw [hBndOrig] at hBR
      cases hBndOpt : evalOptIntervalList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt bounds with
      | error _ => rw [hBndOpt] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOpt, st1Opt⟩
        rw [hBndOpt] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBndsOpt
        rw [← evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgBnd v hv envOpt)] at hBndOpt
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR; cases hLR
        | some srcOpt =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBnds)
            (fun id hBk => (backing_of_cropBuffer srcOpt evBnds).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_cropBuffer srcOrig evBnds).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropBuffer hLR.2.2.1 evBnds) hAcond
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | cropDim hLOrig hIvOrig hBodyOrig =>
      rename_i st1Orig srcOrig ivV
      have hAgIv : ∀ v, intervalMentionsVar v bounds = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold intervalMentionsAny at hBndNB
          have : aliasesB.any (fun w => intervalMentionsVar w bounds) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hBndNB; cases hBndNB
        exact (eraseVars_eq_self hvNot).symm
      have hLR := envRel_lookupBuf hInv.env_noB_rel src
      have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
      rw [hL2E] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none =>
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR; cases hLR
      | some srcOpt =>
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        rw [evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig _ (fun v hv => hAgIv v hv envOrig)] at hIvOrig
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
          (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig)
          (srcOrig.dim dim).bounds hP.1 hInv.env_noB_rel.val_rel
        rw [hIvOrig] at hIvR
        cases hIvOpt : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt bounds
            (srcOrig.dim dim).bounds with
        | error _ => rw [hIvOpt] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOpt, st1Opt⟩
          rw [hIvOpt] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivOpt
          rw [← evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt _ (fun v hv => hAgIv v hv envOpt), ← hDimEq] at hIvOpt
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivV.min ivV.max)
            (fun id hBk => (backing_of_cropDim srcOpt dim ivV.min ivV.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_cropDim srcOrig dim ivV.min ivV.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropDim hLR.2.2.1 dim ivV.min ivV.max) hAcond
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .cropDim hLOpt hIvOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | sliceBuffer hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVals
      have hAgAt : ∀ v, exprMentionsVarOptList v atCoords = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold exprOptListMentionsAny at hAtNB
          have : aliasesB.any (fun w => exprMentionsVarOptList w atCoords) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hAtNB; cases hAtNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords envOrig (eraseVars aliasesB envOrig) stOrig
        (fun v hv => hAgAt v hv envOrig)] at hAtOrig
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords
        (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP.1 hInv.env_noB_rel.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalOptIntExprList rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt atCoords with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        rw [← evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atCoords envOpt (eraseVars aliasesB envOpt) stOpt
          (fun v hv => hAgAt v hv envOpt)] at hAtOpt
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR; cases hLR
        | some srcOpt =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atVals)
            (fun id hBk => (backing_of_sliceBuffer srcOpt atVals).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_sliceBuffer srcOrig atVals).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceBuffer hLR.2.2.1 atVals) hAcond
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | sliceDim hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVal
      have hAgAt : ∀ v, exprMentionsVar v atCoord = true → ∀ env : Env, env v = eraseVars aliasesB env v := by
        intro v hv env
        have hvNot : v ∉ aliasesB := fun hm => by
          unfold exprMentionsAnyVar at hAtNB
          have : aliasesB.any (fun w => exprMentionsVar w atCoord) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
          rw [this] at hAtNB; cases hAtNB
        exact (eraseVars_eq_self hvNot).symm
      rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (fun v hv => hAgAt v hv envOrig)] at hAtOrig
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := eraseVars aliasesB envOpt)
        (envOrig := eraseVars aliasesB envOrig) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_noB_rel.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalIntExpr rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt atCoord with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (fun v hv => hAgAt v hv envOpt)] at hAtOpt
        have hLR := envRel_lookupBuf hInv.env_noB_rel src
        have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
        rw [hL2E] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR; cases hLR
        | some srcOpt =>
          have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
            unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
          rw [hL1E] at hLR
          have hSymNotB : sym ∉ aliasesB := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · exact varIn_eq_false.mp hBranch.1
            · exact varIn_eq_false.mp hBranch.1.2
          have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
            simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            exact varIn_eq_false.mp hBranch.1.1
          have hChkBody : checkBodyBForInPlace
              (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
            split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
            · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
            · rename_i hF; simp only [hF]; exact hBranch.2
          have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atVal)
            (fun id hBk => (backing_of_sliceDim srcOpt dim atVal).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (fun id hBk => (backing_of_sliceDim srcOrig dim atVal).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceDim hLR.2.2.1 dim atVal) hAcond
          obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
            checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
          exact ⟨φ', mask', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .transpose sym src perm body, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨hSrcNB, hBranch⟩
    have hSrcNotB := varIn_eq_false.mp hSrcNB
    cases hEv with
    | transpose hLOrig hBodyOrig =>
      rename_i srcOrig
      have hLR := envRel_lookupBuf hInv.env_noB_rel src
      have hL2E : (eraseVars aliasesB envOrig).lookupBuf src = some srcOrig := by
        unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOrig
      rw [hL2E] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none =>
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = none := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR; cases hLR
      | some srcOpt =>
        have hL1E : (eraseVars aliasesB envOpt).lookupBuf src = some srcOpt := by
          unfold Env.lookupBuf; rw [eraseVars_eq_self hSrcNotB]; exact hLOpt
        rw [hL1E] at hLR
        have hSymNotB : sym ∉ aliasesB := by
          split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          · exact varIn_eq_false.mp hBranch.1
          · exact varIn_eq_false.mp hBranch.1.2
        have hAcond : varIn aliasesA src = false → sym ∉ aliasesA := fun hF => by
          simp only [hF, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          exact varIn_eq_false.mp hBranch.1.1
        have hChkBody : checkBodyBForInPlace
            (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA) aliasesB body = true := by
          split at hBranch <;> simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBranch
          · rename_i hT; simp only [hT, ↓reduceIte]; exact hBranch.2
          · rename_i hF; simp only [hF]; exact hBranch.2
        have hInv1 := phase1Inv_set_view hInv hSrcNotB hSymNotB hLOpt hLOrig (bufRel_transpose hLR.1 perm)
          (fun _ h => h) (fun _ h => h) (bufCoordMapInRange_transpose srcOpt perm) hAcond
        obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
          checkBodyBForInPlace_complete hRef hP hChkBody hInv1 hBodyOrig
        exact ⟨φ', mask', stOpt', .transpose hLOpt hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩
  | .letStmt lets body isCl isCo maxS, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    unfold checkBodyBForInPlace at hChk; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hChk
    rcases hChk with ⟨⟨⟨⟨hIsCl, hNoBound⟩, hNoMA⟩, hNoMB⟩, hChkBody⟩
    subst isCl
    have hNoBoundB : lets.any (fun p => varIn aliasesB p.1) = false := by
      rw [List.any_eq_false] at hNoBound ⊢
      intro p hp hB
      exact hNoBound p hp (by simp [hB])
    cases hEv with
    | let_stmt hLetsOrig hBodyOrig =>
      rename_i envOrig₁ st1Orig
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOrig
      have hLetsOrigEr := evalLetExprBindings_eraseVars rtEnv.exprFns (fun _ => true) aliasesB lets
        envOrig envOrig₁ stOrig st1Orig hNoBoundB hNoMB hLetsOrig
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets
        (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP.1 hInv.env_noB_rel.val_rel
      rw [hLetsOrigEr] at hLR
      cases hLetsOptEr : evalLetExprBindings rtEnv.exprFns (fun _ => true) (eraseVars aliasesB envOpt) stOpt lets with
      | error _ => rw [hLetsOptEr] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨envOptEr₁, st1Opt⟩
        rw [hLetsOptEr] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hAgLetsOpt : ∀ v, exprMentionsVarLets v lets = true → eraseVars aliasesB envOpt v = envOpt v := by
          intro v hv
          have hvNot : v ∉ aliasesB := fun hm => by
            unfold exprLetsMentionsAny at hNoMB
            have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
            rw [this] at hNoMB; cases hNoMB
          exact eraseVars_eq_self hvNot
        obtain ⟨envOpt₁, hLetsOpt, _⟩ :=
          evalLetExprBindings_env_congr_full rtEnv.exprFns (fun _ => true) lets
            (eraseVars aliasesB envOpt) envOpt stOpt stOpt envOptEr₁ hAgLetsOpt hLetsOptEr
        have hLetsOptEr2 := evalLetExprBindings_eraseVars rtEnv.exprFns (fun _ => true) aliasesB lets
          envOpt envOpt₁ stOpt stOpt hNoBoundB hNoMB hLetsOpt
        have hErEq : eraseVars aliasesB envOpt₁ = envOptEr₁ := by
          have := hLetsOptEr2.symm.trans hLetsOptEr
          simp only [Except.ok.injEq, Prod.mk.injEq] at this; exact this.1
        have hEnvNoB1 := envRel_applyLetEnv false hP.1 (by rfl) hInv.env_noB_rel
          (hErEq ▸ hLetsOptEr) hLetsOrigEr
        simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hEnvNoB1
        have hNotBoundOfMemB : ∀ v ∈ aliasesB, lets.any (fun p => p.1 == v) = false := by
          intro v hv
          rw [List.any_eq_false] at hNoBound ⊢
          intro p hp hEq
          have hEq' : p.1 = v := beq_iff_eq.mp hEq
          exact hNoBound p hp (by simp [varIn_eq_true.mpr (hEq' ▸ hv)])
        have hInv1 : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt₁ envOrig₁ := {
          st_rel := hInv.st_rel, n0_le_idA := hInv.n0_le_idA, n0_le_idB := hInv.n0_le_idB
          phi_idA := hInv.phi_idA, idB_lt := hInv.idB_lt, idB_fresh_range := hInv.idB_fresh_range
          compat_AB := hInv.compat_AB, bufB_opt_bk := hInv.bufB_opt_bk, bufB_orig_bk := hInv.bufB_orig_bk
          bufB_meta := hInv.bufB_meta, bufB_range := hInv.bufB_range, bufB_nb := hInv.bufB_nb
          disj_AB := hInv.disj_AB
          aliasesB_eq := fun v hv => by
            have hNB := hNotBoundOfMemB v hv
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt v hNB hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig v hNB hLetsOrig]
            exact hInv.aliasesB_eq v hv
          env_noB_rel := hEnvNoB1
          idA_tracked := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idA rvu := by
              intro u rvu hu hm hId
              rcases hInv.idA_tracked u rvu hu hId with hInA | hInB
              · unfold exprLetsMentionsAny at hNoMA
                have : aliasesA.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                rw [this] at hNoMA; cases hNoMA
              · unfold exprLetsMentionsAny at hNoMB
                have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
                rw [this] at hNoMB; cases hNoMB
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idA lets envOpt stOpt envOpt₁ stOpt hP.1 hNo hLetsOpt v rv hv with hN | ⟨_, hOld⟩
            · exact absurd hHas hN
            · exact hInv.idA_tracked v rv hOld hHas
          idB_absent := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOrig u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idB rvu := by
              intro u rvu hu hm hId
              have hInB := hInv.idB_absent u rvu hu hId
              unfold exprLetsMentionsAny at hNoMB
              have : aliasesB.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInB, hm⟩
              rw [this] at hNoMB; cases hNoMB
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idB lets envOrig stOrig envOrig₁ stOrig hP.1 hNo hLetsOrig v rv hv with hN | ⟨_, hOld⟩
            · exact absurd hHas hN
            · exact hInv.idB_absent v rv hOld hHas
        }
        obtain ⟨φ', mask', stOpt', hBodyOpt, hSt', hMask', hExt, hM1, hM2⟩ :=
          checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
        exact ⟨φ', mask', stOpt', .let_stmt hLetsOpt (by simpa [applyLetEnv] using hBodyOpt),
          hSt', hMask', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .check _, _, _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkBodyBForInPlace] at hChk

/-! #### 4.5 `PhiExtExcept`, `TryAliasInv`, and `tryAliasTarget` Verification -/

/-- Extension of `φ` to `φ'` that removes `idA` from the domain (`φ' idA = none`), preserves all
    other existing bindings of `φ`, and maps any newly introduced bindings strictly into fresh
    allocations (`≥ hOpt.allocs.length` / `≥ hOrig.allocs.length`). -/
def PhiExtExcept (idA : AllocId) (hOpt hOrig : Heap) (φ φ' : AllocId → Option AllocId) : Prop :=
  φ' idA = none ∧
  (∀ id1 id2, id1 ≠ idA → φ id1 = some id2 → φ' id1 = some id2) ∧
  (∀ id1 id2, φ' id1 = some id2 →
    (id1 ≠ idA ∧ φ id1 = some id2) ∨
    (hOpt.allocs.length ≤ id1.id ∧ hOrig.allocs.length ≤ id2.id))

theorem heap_freeIfAlive_get?_ne (h : Heap) {id target : AllocId} (hne : id ≠ target) :
    (h.freeIfAlive target).get? id = h.get? id := by
  unfold Heap.freeIfAlive Heap.get?
  cases hG : h.allocs[target.id]? with
  | none => rfl
  | some a =>
    dsimp only
    split
    · have hIdNe : id.id ≠ target.id := fun heq => hne (by cases id; cases target; simp_all)
      exact List.getElem?_set_ne (Ne.symm hIdNe)
    · rfl

theorem heap_freeIfAlive_length (h : Heap) (target : AllocId) :
    (h.freeIfAlive target).allocs.length = h.allocs.length := by
  unfold Heap.freeIfAlive
  cases h.allocs[target.id]? with
  | none => rfl
  | some a => dsimp only; split <;> simp

/-- Exiting the rewritten `allocate symB` scope drops `idA` from `φ'`, clears the cell-agreement
    mask back to `True`, frees `idB` on the original heap, and establishes `PhiExtExcept idA`. -/
theorem stateRel_drop_idA_free_idB {n₀ : Nat} {idA idB : AllocId}
    {φ φ' : AllocId → Option AllocId} {mask' : AllocId → Coord → Prop}
    {stOpt stOrig stOrig1 stOpt' stOrig' : RuntimeState}
    (hSt' : StateRel n₀ φ' mask' stOpt' stOrig')
    (hMask' : ∀ id, id ≠ idA → ∀ k, mask' id k)
    (hExt : PhiExt stOpt.heap stOrig1.heap (fun id => if id == idA then some idB else φ id) φ')
    (hN0LeOrig : n₀ ≤ stOrig.heap.allocs.length)
    (hIdBEq : idB.id = stOrig.heap.allocs.length)
    (hOrig1Len : stOrig.heap.allocs.length ≤ stOrig1.heap.allocs.length) :
    let φDrop : AllocId → Option AllocId := fun id => if id == idA then none else φ' id
    StateRel n₀ φDrop (fun _ _ => True) stOpt' { stOrig' with heap := stOrig'.heap.freeIfAlive idB } ∧
    PhiExtExcept idA stOpt.heap stOrig.heap φ φDrop := by
  have hφA : φ' idA = some idB := hExt.1 idA idB (by simp)
  have hNoOtherIdB : ∀ id1, id1 ≠ idA → φ' id1 ≠ some idB := fun id1 hNe hEq =>
    hNe (hSt'.1.inj id1 idA idB hEq hφA)
  dsimp only
  refine ⟨⟨?_, hSt'.2.1, hSt'.2.2.1, hSt'.2.2.2⟩, ?_⟩
  · exact {
      n0_le_opt := hSt'.1.n0_le_opt
      n0_le_orig := by rw [heap_freeIfAlive_length]; exact hSt'.1.n0_le_orig
      init_fixed := fun id hid => by
        obtain ⟨h1, _, h3⟩ := hSt'.1.init_fixed id hid
        have hNeA : id ≠ idA := fun hEq => by
          subst hEq
          have hBId := congrArg AllocId.id (Option.some.inj (hφA.symm.trans h1))
          omega
        have hNeB : id ≠ idB := fun hEq => by rw [hEq] at hid; omega
        refine ⟨by simp [beq_false_of_ne hNeA, h1], fun _ => trivial, ?_⟩
        rw [heap_freeIfAlive_get?_ne _ hNeB]; exact h3
      dom_lt := fun id1 id2 hφ => by
        by_cases hA : id1 = idA
        · subst id1; simp at hφ
        · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
          have hD := hSt'.1.dom_lt id1 id2 hφ
          exact ⟨hD.1, by rw [heap_freeIfAlive_length]; exact hD.2⟩
      inj := fun i1 j1 i2 h1 h2 => by
        by_cases hA1 : i1 = idA
        · subst i1; simp at h1
        · by_cases hA2 : j1 = idA
          · subst j1; simp at h2
          · simp only [beq_false_of_ne hA1, Bool.false_eq_true, ↓reduceIte] at h1
            simp only [beq_false_of_ne hA2, Bool.false_eq_true, ↓reduceIte] at h2
            exact hSt'.1.inj i1 j1 i2 h1 h2
      mask_fresh := fun _ _ _ => trivial
      alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by
        by_cases hA : id1 = idA
        · subst id1; simp at hφ
        · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
          have hNeB : id2 ≠ idB := fun hEq => hNoOtherIdB id1 hA (hEq ▸ hφ)
          rw [heap_freeIfAlive_get?_ne _ hNeB] at hG2
          obtain ⟨hComp, hCells⟩ := hSt'.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
          exact ⟨hComp, fun hAl k _ => hCells hAl k (hMask' id1 hA k)⟩
    }
  · refine ⟨by simp, fun id1 id2 hNeA hφ => ?_, fun id1 id2 hφ => ?_⟩
    · simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte]
      exact hExt.1 id1 id2 (by simp [beq_false_of_ne hNeA, hφ])
    · by_cases hA : id1 = idA
      · subst id1; simp at hφ
      · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
        rcases hExt.2 id1 id2 hφ with hOld | ⟨hGe1, hGe2⟩
        · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hOld
          exact Or.inl ⟨hA, hOld⟩
        · exact Or.inr ⟨hGe1, Nat.le_trans hOrig1Len hGe2⟩

/-- Exiting the outer rewritten `allocate symA` scope frees both `idA` (opt) and `idAOrig` (orig)
    and upgrades `PhiExtExcept idA` back to a full `PhiExt`. -/
theorem stateRel_outer_alloc_drop {n₀ : Nat} {idA idAOrig : AllocId}
    {φ0 φ' : AllocId → Option AllocId}
    {st0Opt st0Orig st1Opt st1Orig stBodyOpt stBodyOrig : RuntimeState}
    (hSt0 : StateRel n₀ φ0 (fun _ _ => True) st0Opt st0Orig)
    (hStBody : StateRel n₀ φ' (fun _ _ => True) stBodyOpt stBodyOrig)
    (hExt : PhiExtExcept idA st1Opt.heap st1Orig.heap
      (fun id => if id == idA then some idAOrig else φ0 id) φ')
    (hIdAEq : idA.id = st0Opt.heap.allocs.length)
    (hIdAOrigEq : idAOrig.id = st0Orig.heap.allocs.length)
    (h1OptLen : st1Opt.heap.allocs.length = st0Opt.heap.allocs.length + 1)
    (h1OrigLen : st1Orig.heap.allocs.length = st0Orig.heap.allocs.length + 1) :
    StateRel n₀ φ' (fun _ _ => True)
      { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idA }
      { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idAOrig } ∧
    PhiExt st0Opt.heap st0Orig.heap φ0 φ' := by
  have hNoDomA : φ' idA = none := hExt.1
  have hNoRangeAOrig : ∀ id1, φ' id1 ≠ some idAOrig := by
    intro id1 hEq
    rcases hExt.2.2 id1 idAOrig hEq with ⟨hNeA, h1⟩ | ⟨_, hGe2⟩
    · simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte] at h1
      have := (hSt0.1.dom_lt id1 idAOrig h1).2; omega
    · omega
  refine ⟨⟨?_, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩, ?_⟩
  · exact {
      n0_le_opt := by rw [heap_freeIfAlive_length]; exact hStBody.1.n0_le_opt
      n0_le_orig := by rw [heap_freeIfAlive_length]; exact hStBody.1.n0_le_orig
      init_fixed := fun id hid => by
        obtain ⟨h1, _, h3⟩ := hStBody.1.init_fixed id hid
        have hNeA : id ≠ idA := fun hEq => by rw [hEq] at hid; have := hSt0.1.n0_le_opt; omega
        have hNeAO : id ≠ idAOrig := fun hEq => by rw [hEq] at hid; have := hSt0.1.n0_le_orig; omega
        refine ⟨h1, fun _ => trivial, ?_⟩
        rw [heap_freeIfAlive_get?_ne _ hNeA, heap_freeIfAlive_get?_ne _ hNeAO]; exact h3
      dom_lt := fun id1 id2 hφ => by
        have hD := hStBody.1.dom_lt id1 id2 hφ
        exact ⟨by rw [heap_freeIfAlive_length]; exact hD.1, by rw [heap_freeIfAlive_length]; exact hD.2⟩
      inj := hStBody.1.inj
      mask_fresh := fun _ _ _ => trivial
      alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by
        have hNeA : id1 ≠ idA := fun hEq => by rw [hEq, hNoDomA] at hφ; cases hφ
        have hNeAO : id2 ≠ idAOrig := fun hEq => hNoRangeAOrig id1 (hEq ▸ hφ)
        rw [heap_freeIfAlive_get?_ne _ hNeA] at hG1
        rw [heap_freeIfAlive_get?_ne _ hNeAO] at hG2
        exact hStBody.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
    }
  · refine ⟨fun id1 id2 hφ => ?_, fun id1 id2 hφ => ?_⟩
    · have hLt := (hSt0.1.dom_lt id1 id2 hφ).1
      have hNeA : id1 ≠ idA := fun hEq => by rw [hEq] at hLt; omega
      exact hExt.2.1 id1 id2 hNeA (by simp [beq_false_of_ne hNeA, hφ])
    · rcases hExt.2.2 id1 id2 hφ with ⟨hNeA, h1⟩ | ⟨hGe1, hGe2⟩
      · simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte] at h1
        exact Or.inl h1
      · exact Or.inr ⟨by omega, by omega⟩

theorem evalDimExpr_state_indep (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env : Env} {st1 st2 : RuntimeState} {de : DimExpr} {ds df : Int} {dv : DimVal}
    (hP : isPureDimExpr de = true)
    (hEv : evalDimExpr fnEnv td env st1 de ds df = .ok (dv, st1)) :
    evalDimExpr fnEnv td env st2 de ds df = .ok (dv, st2) := by
  rcases de with ⟨⟨min?, max?⟩, str?, fl?⟩
  simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hP
  unfold evalDimExpr evalIntervalExpr at hEv ⊢
  cases min? <;> cases max? <;> simp only [bind, Except.bind] at hEv ⊢
  · cases hEv
  · cases hEv
  · cases hEv
  · rename_i loE hiE
    have hOptIndep : ∀ (e? : Option Expr) (defV : Int) (s1 s2 : RuntimeState) (v : Int),
        isPureOptExpr e? = true →
        evalOptIntExpr fnEnv td env s1 e? defV = .ok (v, s1) →
        evalOptIntExpr fnEnv td env s2 e? defV = .ok (v, s2) := by
      intro e? defV s1 s2 v hp he
      cases e? with
      | none => simp [evalOptIntExpr] at he ⊢; exact he
      | some e => exact (evalIntExpr_ok_iff_evalPureInt_ok hp).mpr ⟨((evalIntExpr_ok_iff_evalPureInt_ok hp).mp he).1, rfl⟩
    have hOptSt : ∀ (e? : Option Expr) (defV : Int) (s1 s' : RuntimeState) (v : Int),
        isPureOptExpr e? = true → evalOptIntExpr fnEnv td env s1 e? defV = .ok (v, s') → s' = s1 := by
      intro e? defV s1 s' v hp he
      cases e? with
      | none => simp [evalOptIntExpr] at he; exact he.2.symm
      | some e => exact ((evalIntExpr_ok_iff_evalPureInt_ok hp).mp he).2
    cases h1 : evalIntExpr fnEnv td env st1 loE with
    | error _ => rw [h1] at hEv; cases hEv
    | ok p1 =>
      rcases p1 with ⟨v1, s1⟩; rw [h1] at hEv
      have hs1 := ((evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.1).mp h1).2; subst s1; dsimp only at hEv
      have h1' : evalIntExpr fnEnv td env st2 loE = .ok (v1, st2) :=
        (evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.1).mpr
          ⟨((evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.1).mp h1).1, rfl⟩
      rw [h1']; dsimp only
      cases h2 : evalIntExpr fnEnv td env st1 hiE with
      | error _ => rw [h2] at hEv; cases hEv
      | ok p2 =>
        rcases p2 with ⟨v2, s2⟩; rw [h2] at hEv
        have hs2 := ((evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.2).mp h2).2; subst s2; dsimp only at hEv
        have h2' : evalIntExpr fnEnv td env st2 hiE = .ok (v2, st2) :=
          (evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.2).mpr
            ⟨((evalIntExpr_ok_iff_evalPureInt_ok hP.1.1.2).mp h2).1, rfl⟩
        rw [h2']; dsimp only
        cases h3 : evalOptIntExpr fnEnv td env st1 str? ds with
        | error _ => rw [h3] at hEv; cases hEv
        | ok p3 =>
          rcases p3 with ⟨v3, s3⟩; rw [h3] at hEv
          have hs3 := hOptSt str? ds st1 s3 v3 hP.1.2 h3; subst s3; dsimp only at hEv
          rw [hOptIndep str? ds st1 st2 v3 hP.1.2 h3]; dsimp only
          cases h4 : evalOptIntExpr fnEnv td env st1 fl? df with
          | error _ => rw [h4] at hEv; cases hEv
          | ok p4 =>
            rcases p4 with ⟨v4, s4⟩; rw [h4] at hEv
            have hs4 := hOptSt fl? df st1 s4 v4 hP.2 h4; subst s4; dsimp only at hEv
            rw [hOptIndep fl? df st1 st2 v4 hP.2 h4]; dsimp only
            simp only [Except.ok.injEq, Prod.mk.injEq] at hEv ⊢
            exact ⟨hEv.1, trivial⟩

theorem evalDimExprs_state_indep (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env : Env} {st1 st2 : RuntimeState} {dims : List DimExpr} {ds df : Int} {vals : List DimVal}
    (hP : dims.all isPureDimExpr = true)
    (hEv : evalDimExprs fnEnv td env st1 dims ds df = .ok (vals, st1)) :
    evalDimExprs fnEnv td env st2 dims ds df = .ok (vals, st2) := by
  unfold evalDimExprs at hEv ⊢
  suffices ∀ (xs : List DimExpr) (acc : List DimVal),
      xs.all isPureDimExpr = true →
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env s d ds df; .ok (acc ++ [dv], s')) (acc, st1) = .ok (vals, st1) →
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env s d ds df; .ok (acc ++ [dv], s')) (acc, st2) = .ok (vals, st2) from
    this dims [] hP hEv
  intro xs; induction xs with
  | nil =>
    intro acc _ h
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h ⊢
    exact ⟨h.1, trivial⟩
  | cons d rest ih =>
    intro acc hp h
    simp only [List.all_cons, Bool.and_eq_true] at hp
    simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
    cases hd : evalDimExpr fnEnv td env st1 d ds df with
    | error _ => rw [hd] at h; cases h
    | ok p =>
      rcases p with ⟨dv0, s1⟩; rw [hd] at h; dsimp only at h
      have hs1 : s1 = st1 := by
        rcases d with ⟨⟨min?, max?⟩, str?, fl?⟩
        simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hp
        unfold evalDimExpr evalIntervalExpr at hd
        cases min? <;> cases max? <;> simp only [bind, Except.bind] at hd
        · cases hd
        · cases hd
        · cases hd
        · rename_i loE hiE
          have hOptSt : ∀ (e? : Option Expr) (defV : Int) (s s' : RuntimeState) (v : Int),
              isPureOptExpr e? = true → evalOptIntExpr fnEnv td env s e? defV = .ok (v, s') → s' = s := by
            intro e? defV s s' v hp' he
            cases e? with
            | none => simp [evalOptIntExpr] at he; exact he.2.symm
            | some e => exact ((evalIntExpr_ok_iff_evalPureInt_ok hp').mp he).2
          cases h1 : evalIntExpr fnEnv td env st1 loE with
          | error _ => rw [h1] at hd; cases hd
          | ok p1 =>
            rcases p1 with ⟨v1, q1⟩; rw [h1] at hd
            have hq1 := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1.1.1.1).mp h1).2; subst q1; dsimp only at hd
            cases h2 : evalIntExpr fnEnv td env st1 hiE with
            | error _ => rw [h2] at hd; cases hd
            | ok p2 =>
              rcases p2 with ⟨v2, q2⟩; rw [h2] at hd
              have hq2 := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1.1.1.2).mp h2).2; subst q2; dsimp only at hd
              cases h3 : evalOptIntExpr fnEnv td env st1 str? ds with
              | error _ => rw [h3] at hd; cases hd
              | ok p3 =>
                rcases p3 with ⟨v3, q3⟩; rw [h3] at hd
                have hq3 := hOptSt str? ds st1 q3 v3 hp.1.1.2 h3; subst q3; dsimp only at hd
                cases h4 : evalOptIntExpr fnEnv td env st1 fl? df with
                | error _ => rw [h4] at hd; cases hd
                | ok p4 =>
                  rcases p4 with ⟨v4, q4⟩; rw [h4] at hd; dsimp only at hd
                  simp only [Except.ok.injEq, Prod.mk.injEq] at hd
                  rw [← hd.2]; exact hOptSt fl? df st1 q4 v4 hp.1.2 h4
      subst s1
      rw [evalDimExpr_state_indep fnEnv td hp.1 hd]; dsimp only
      exact ih (acc ++ [dv0]) hp.2 h

theorem evalDimExprs_stride_one_of_isNone {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dims : List DimExpr} {vals : List DimVal}
    (hP : dims.all isPureDimExpr = true)
    (hNone : dims.all (fun d => d.stride.isNone) = true)
    (hEv : evalDimExprs fnEnv td env st dims 1 DimVal.unfolded = .ok (vals, st)) :
    ∀ dv ∈ vals, dv.stride = 1 := by
  obtain ⟨hLen, hGet⟩ := evalDimExprs_getElem? fnEnv td env st (List.all_eq_true.mp hP) hEv
  intro dv hdv
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv
  have hiD : i < dims.length := hLen ▸ hi
  have hdEv := hGet i dims[i] vals[i] (List.getElem?_eq_getElem hiD) (List.getElem?_eq_getElem hi)
  have hStrN : dims[i].stride.isNone = true := (List.all_eq_true.mp hNone) dims[i] (List.getElem_mem hiD)
  rcases hDi : dims[i] with ⟨⟨min?, max?⟩, str?, fl?⟩
  rw [hDi] at hdEv hStrN
  cases str? with
  | some _ => simp at hStrN
  | none =>
    unfold evalDimExpr evalIntervalExpr at hdEv
    cases min? <;> cases max? <;> simp only [bind, Except.bind] at hdEv
    · cases hdEv
    · cases hdEv
    · cases hdEv
    · rename_i loE hiE
      cases h1 : evalIntExpr fnEnv td env st loE with
      | error _ => rw [h1] at hdEv; cases hdEv
      | ok p1 =>
        rw [h1] at hdEv; dsimp only at hdEv
        cases h2 : evalIntExpr fnEnv td env p1.2 hiE with
        | error _ => rw [h2] at hdEv; cases hdEv
        | ok p2 =>
          rw [h2] at hdEv; dsimp only [evalOptIntExpr] at hdEv
          cases fl? with
          | none =>
            dsimp only at hdEv
            simp only [Except.ok.injEq, Prod.mk.injEq] at hdEv
            rw [← hdEv.1]
          | some fe =>
            dsimp only at hdEv
            cases h4 : evalIntExpr fnEnv td env p2.2 fe with
            | error _ => rw [h4] at hdEv; cases hdEv
            | ok p4 =>
              rw [h4] at hdEv; dsimp only at hdEv
              simp only [Except.ok.injEq, Prod.mk.injEq] at hdEv
              rw [← hdEv.1]

/-- Invariant carried along the wrapper chain inside `allocate symA storageA esA dimsA` while
    `tryAliasTarget` searches for a same-scope `allocate symB` to eliminate. -/
structure TryAliasInv (fnEnv : PureExprEnv) (n₀ : Nat)
    (symA : Var) (storageA : MemoryType) (esA : Expr) (dimsA : List DimExpr)
    (idA idAOrig : AllocId) (bufAOpt bufAOrig : BufferVal)
    (esValA : Int) (rawDimsA : List DimVal)
    (envAOpt envAOrig : Env) (aliasesA shadowed : List Var)
    (φ : AllocId → Option AllocId) (stOpt stOrig : RuntimeState)
    (envOpt envOrig : Env) : Prop where
  st_rel : StateRel n₀ φ (fun _ _ => True) stOpt stOrig
  env_rel : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig
  n0_le_idA : n₀ ≤ idA.id
  phi_idA : φ idA = some idAOrig
  symA_in_shadowed : symA ∈ shadowed
  bufA_opt_val : bufAOpt = BufferVal.mk (.alloc idA) esValA (dropTrailingBroadcasts rawDimsA)
    (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length)
  bufA_orig_val : bufAOrig = BufferVal.mk (.alloc idAOrig) esValA (dropTrailingBroadcasts rawDimsA)
    (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length)
  esA_ge : esValA ≥ 0
  dimsA_ok : (dropTrailingBroadcasts rawDimsA).all (fun d => decide (d.allocExtent ≥ 0)) = true
  allocA_live : ∃ aA, stOpt.heap.get? idA = some aA ∧ aA.alive = true ∧
    aA.dims = dropTrailingBroadcasts rawDimsA ∧ aA.elemSize = esValA ∧ aA.storage = storageA
  esA_eval_opt : ∀ st, evalIntExpr fnEnv (fun _ => true) envAOpt st esA = .ok (esValA, st)
  dimsA_eval_opt : ∀ st, evalDimExprs fnEnv (fun _ => true) envAOpt st dimsA 1 DimVal.unfolded = .ok (rawDimsA, st)
  esA_eval_orig : ∀ st, evalIntExpr fnEnv (fun _ => true) envAOrig st esA = .ok (esValA, st)
  dimsA_eval_orig : ∀ st, evalDimExprs fnEnv (fun _ => true) envAOrig st dimsA 1 DimVal.unfolded = .ok (rawDimsA, st)
  env_symA : envOpt symA = some (.buf bufAOpt) ∧ envOrig symA = some (.buf bufAOrig)
  unshadowed_eq : ∀ v, v ∉ shadowed → envOpt v = envAOpt v ∧ envOrig v = envAOrig v
  idA_tracked : ∀ v rv, envOpt v = some rv → ValHasAllocId idA rv → v ∈ aliasesA

theorem tryAliasInv_set_view {fnEnv : PureExprEnv} {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig srcOpt srcOrig bOpt bOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal}
    {envAOpt envAOrig envOpt envOrig : Env}
    {aliasesA shadowed : List Var} {sym src : Var}
    {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState}
    (hInv : TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymNeA : sym ≠ symA)
    (hLOpt : envOpt.lookupBuf src = some srcOpt)
    (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig)
    (hBkOpt : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hRange : BufCoordMapInRange bOpt) :
    TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig
      (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA.filter (· != sym))
      (sym :: shadowed) φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) where
  st_rel := hInv.st_rel
  env_rel := by
    have hLR := envRel_lookupBuf hInv.env_rel src
    rw [hLOpt, hLOrig] at hLR
    have hSet := envRel_set_buf_unmasked hInv.env_rel sym hRel (fun _ _ _ => trivial) hRange
      (fun id a hBk hLt hG => hLR.2.2.2 id a (hBkOpt id hBk) hLt hG)
    simpa using hSet
  n0_le_idA := hInv.n0_le_idA
  phi_idA := hInv.phi_idA
  symA_in_shadowed := List.mem_cons_of_mem _ hInv.symA_in_shadowed
  bufA_opt_val := hInv.bufA_opt_val
  bufA_orig_val := hInv.bufA_orig_val
  esA_ge := hInv.esA_ge
  dimsA_ok := hInv.dimsA_ok
  allocA_live := hInv.allocA_live
  esA_eval_opt := hInv.esA_eval_opt
  dimsA_eval_opt := hInv.dimsA_eval_opt
  esA_eval_orig := hInv.esA_eval_orig
  dimsA_eval_orig := hInv.dimsA_eval_orig
  env_symA := by rw [Env.set_ne _ _ (Ne.symm hSymNeA), Env.set_ne _ _ (Ne.symm hSymNeA)]; exact hInv.env_symA
  unshadowed_eq := fun v hv => by
    have hNe : v ≠ sym := fun h => hv (h ▸ List.mem_cons_self)
    rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
    exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm))
  idA_tracked := fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
      have hSrcA : src ∈ aliasesA :=
        hInv.idA_tracked src (.buf srcOpt) (lookupBuf_eq_env hLOpt) (hBkOpt idA hHas)
      simp [varIn_eq_true.mpr hSrcA]
    · rw [Env.set_ne _ _ hvs] at hv
      have hInA := hInv.idA_tracked v rv hv hHas
      have hFilt : v ∈ aliasesA.filter (· != sym) := List.mem_filter.mpr ⟨hInA, bne_iff_ne.mpr hvs⟩
      split
      · exact List.mem_cons_of_mem _ hFilt
      · exact hFilt

/-- Shared helper constructing `Phase1Inv` at a direct `.clone` or `.crop` hit inside `tryAliasTarget`. -/
theorem phase1Inv_of_direct_hit {fnEnv : PureExprEnv} {n₀ : Nat}
    {symA symB : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig idB : AllocId} {bufAOpt bufAOrig bufBOpt bufBOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {dimsBVal : List DimVal}
    {envAOpt envAOrig envOpt envOrig : Env} {aliasesA shadowed : List Var}
    {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState} {hNewOrig : Heap}
    (hInv : TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymBNotA : symB ∉ aliasesA)
    (hAllocB : stOrig.heap.alloc dimsBVal esValA storageA = (idB, bufBOrig, hNewOrig))
    (hBkOpt : bufBOpt.backing = .alloc idA)
    (hMeta : bufBOpt.elemSize = bufBOrig.elemSize ∧
      bufBOpt.dims = bufBOrig.dims ∧ bufBOpt.coordMap = bufBOrig.coordMap)
    (hRange : BufCoordMapInRange bufBOpt)
    (hNb : ∀ d ∈ bufBOpt.dims, d.stride ≠ 0)
    (hDimsCompat : dropTrailingBroadcasts rawDimsA = dimsBVal ∨
      ((dropTrailingBroadcasts rawDimsA).length = dimsBVal.length ∧
       (∀ d ∈ dropTrailingBroadcasts rawDimsA, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
       (∀ d ∈ dimsBVal, d.stride ≠ 0 ∧ d.foldFactor ≤ 0))) :
    idB.id = stOrig.heap.allocs.length ∧
    HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA [symB] φ
      stOpt { stOrig with heap := hNewOrig }
      (envOpt.set symB (.buf bufBOpt)) (envOrig.set symB (.buf bufBOrig)) := by
  have hIdBEq : idB = ⟨stOrig.heap.allocs.length⟩ := by
    unfold Heap.alloc at hAllocB; exact (Prod.mk.inj hAllocB).1.symm
  have hBkOrig : bufBOrig.backing = .alloc idB := by
    unfold Heap.alloc at hAllocB
    have h2 := (Prod.mk.inj (Prod.mk.inj hAllocB).2).1
    have h1 := (Prod.mk.inj hAllocB).1
    rw [← h2, ← h1]
  have hNewLen : hNewOrig.allocs.length = stOrig.heap.allocs.length + 1 := by
    unfold Heap.alloc at hAllocB
    have h3 := (Prod.mk.inj (Prod.mk.inj hAllocB).2).2
    rw [← h3]; simp
  have hMetaOrig : HeapMetaPreserved stOrig.heap hNewOrig := by
    intro id a hG
    unfold Heap.alloc at hAllocB
    have h3 := (Prod.mk.inj (Prod.mk.inj hAllocB).2).2
    rw [← h3]
    have hLt : id.id < stOrig.heap.allocs.length := (List.getElem?_eq_some_iff.mp hG).1
    exact ⟨a, by unfold Heap.get?; rw [List.getElem?_append_left hLt]; exact hG, rfl, rfl, rfl, rfl⟩
  have hIdBVal : idB.id = stOrig.heap.allocs.length := by rw [hIdBEq]
  have hGetB : hNewOrig.get? idB = some (Alloc.empty dimsBVal esValA storageA) := by
    unfold Heap.alloc at hAllocB
    have h3 := (Prod.mk.inj (Prod.mk.inj hAllocB).2).2
    rw [← h3, hIdBEq]; unfold Heap.get?
    rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]
  have hStRel : StateRel n₀ φ (fun _ _ => True) stOpt { stOrig with heap := hNewOrig } := by
    refine ⟨?_, hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩
    exact {
      n0_le_opt := hInv.st_rel.1.n0_le_opt
      n0_le_orig := Nat.le_trans hInv.st_rel.1.n0_le_orig (by dsimp only; rw [hNewLen]; omega)
      init_fixed := fun id hid => by
        obtain ⟨h1, h2, h3⟩ := hInv.st_rel.1.init_fixed id hid
        refine ⟨h1, h2, ?_⟩
        have hLt : id.id < stOrig.heap.allocs.length := Nat.lt_of_lt_of_le hid hInv.st_rel.1.n0_le_orig
        unfold Heap.alloc at hAllocB
        have h3' := (Prod.mk.inj (Prod.mk.inj hAllocB).2).2
        rw [← h3']; unfold Heap.get?; rw [List.getElem?_append_left hLt]; exact h3
      dom_lt := fun id1 id2 hφ => by
        have hD := hInv.st_rel.1.dom_lt id1 id2 hφ
        exact ⟨hD.1, Nat.lt_of_lt_of_le hD.2 (by dsimp only; rw [hNewLen]; omega)⟩
      inj := hInv.st_rel.1.inj
      mask_fresh := fun _ _ _ => trivial
      alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by
        have hLt2 := (hInv.st_rel.1.dom_lt id1 id2 hφ).2
        unfold Heap.alloc at hAllocB
        have h3' := (Prod.mk.inj (Prod.mk.inj hAllocB).2).2
        rw [← h3'] at hG2
        unfold Heap.get? at hG2
        rw [List.getElem?_append_left hLt2] at hG2
        exact hInv.st_rel.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
    }
  refine ⟨hIdBVal, hMetaOrig, ?_⟩
  exact {
    st_rel := hStRel
    n0_le_idA := hInv.n0_le_idA
    n0_le_idB := by rw [hIdBVal]; exact hInv.st_rel.1.n0_le_orig
    phi_idA := hInv.phi_idA
    idB_lt := by rw [hIdBVal, hNewLen]; omega
    idB_fresh_range := fun i1 hEq => by
      have hLt := (hInv.st_rel.1.dom_lt i1 idB hEq).2
      rw [hIdBVal] at hLt; omega
    compat_AB := by
      obtain ⟨aA, hGA, hAlA, hDA, hEA, hSA⟩ := hInv.allocA_live
      refine ⟨aA, Alloc.empty dimsBVal esValA storageA, hGA, hGetB, hAlA, rfl, ?_⟩
      exact ⟨hEA, hSA, hAlA, by rw [hDA]; exact hDimsCompat⟩
    bufB_opt_bk := hBkOpt
    bufB_orig_bk := hBkOrig
    bufB_meta := hMeta
    bufB_range := hRange
    bufB_nb := hNb
    disj_AB := fun v hv hm => by
      rw [List.mem_singleton] at hm; subst v; exact hSymBNotA hv
    aliasesB_eq := fun v hv => by
      rw [List.mem_singleton] at hv; subst v; simp [Env.set_same]
    env_noB_rel := by
      have hEq1 : eraseVars [symB] (envOpt.set symB (.buf bufBOpt)) = eraseVars [symB] envOpt := by
        funext v; by_cases hvs : v = symB
        · subst v; rw [eraseVars_eq_none List.mem_cons_self, eraseVars_eq_none List.mem_cons_self]
        · have hN : v ∉ [symB] := by simp [hvs]
          rw [eraseVars_eq_self hN, eraseVars_eq_self hN, Env.set_ne _ _ hvs]
      have hEq2 : eraseVars [symB] (envOrig.set symB (.buf bufBOrig)) = eraseVars [symB] envOrig := by
        funext v; by_cases hvs : v = symB
        · subst v; rw [eraseVars_eq_none List.mem_cons_self, eraseVars_eq_none List.mem_cons_self]
        · have hN : v ∉ [symB] := by simp [hvs]
          rw [eraseVars_eq_self hN, eraseVars_eq_self hN, Env.set_ne _ _ hvs]
      rw [hEq1, hEq2]
      have hErNil : ∀ env : Env, eraseVars [] env = env := fun _ => rfl
      exact envRel_erase_cons symB hInv.env_rel
    idA_tracked := fun v rv hv hHas => by
      by_cases hvs : v = symB
      · subst v; exact Or.inr List.mem_cons_self
      · rw [Env.set_ne _ _ hvs] at hv; exact Or.inl (hInv.idA_tracked v rv hv hHas)
    idB_absent := fun v rv hv hHas => by
      by_cases hvs : v = symB
      · subst v; exact List.mem_cons_self
      · rw [Env.set_ne _ _ hvs] at hv
        have hVR := hInv.env_rel.val_rel v
        rw [hv] at hVR
        cases h1 : envOpt v with
        | none => rw [h1] at hVR; exact hVR.elim
        | some r1 =>
          rw [h1] at hVR
          cases rv with
          | int _ => cases hHas
          | task _ => cases hHas
          | buf b2 =>
            cases r1 with
            | buf b1 =>
              have hBk := hVR.2.2.2; rw [hHas] at hBk
              cases hbk1 : b1.backing with
              | none => rw [hbk1] at hBk; cases hBk
              | const _ => rw [hbk1] at hBk; cases hBk
              | alloc id1 =>
                rw [hbk1] at hBk
                have hLt := (hInv.st_rel.1.dom_lt id1 idB hBk).2
                rw [hIdBVal] at hLt; omega
            | _ => cases hVR
          | ptr p2 =>
            cases p2 with
            | none => cases hHas
            | some q2 =>
              cases r1 with
              | ptr p1 =>
                cases p1 with
                | none => cases hVR
                | some q1 =>
                  have hBk := hVR.2; rw [hHas] at hBk
                  cases hbk1 : q1.backing with
                  | none => rw [hbk1] at hBk; cases hBk
                  | const _ => rw [hbk1] at hBk; cases hBk
                  | alloc id1 =>
                    rw [hbk1] at hBk
                    have hLt := (hInv.st_rel.1.dom_lt id1 idB hBk).2
                    rw [hIdBVal] at hLt; omega
              | _ => cases hVR
  }

private theorem isSelfEmptyGuard?_pure_endpoints {iv : IntervalExpr} {lo hi : Expr}
    (hp : isPureIntervalExpr iv = true) (hM : isSelfEmptyGuard? iv = some (lo, hi)) :
    isPureExpr lo = true ∧ isPureExpr hi = true ∧
    iv = ⟨some (.select (.binOp .lt hi lo) (.const 1) lo),
          some (.select (.binOp .lt hi lo) (.const 0) hi)⟩ := by
  unfold isSelfEmptyGuard? at hM
  rcases iv with ⟨min?, max?⟩
  dsimp only at hM
  split at hM
  · rename_i hi1 lo1 lo2 hi2 lo2' hi2'
    split at hM
    · rename_i hEqs
      simp only [Bool.and_eq_true] at hEqs
      have h1 := exprBeq_eq_true_imp hEqs.1.1.1; subst lo2
      have h2 := exprBeq_eq_true_imp hEqs.1.1.2; subst lo2'
      have h3 := exprBeq_eq_true_imp hEqs.1.2; subst hi2
      have h4 := exprBeq_eq_true_imp hEqs.2; subst hi2'
      simp only [Option.some.injEq, Prod.mk.injEq] at hM
      rcases hM with ⟨hlEq, hhEq⟩; subst lo1; subst hi1
      simp only [isPureIntervalExpr, isPureOptExpr, isPureExpr, Bool.and_eq_true] at hp
      exact ⟨hp.1.2, hp.2.2, rfl⟩
    · cases hM
  · cases hM

private theorem evalPureExpr_lt_inv {fnEnv : PureExprEnv} {env : Env} {a b : Expr} {vc : RuntimeVal}
    (hpb : isPureExpr b = true)
    (h : evalPureExpr fnEnv env (.binOp .lt a b) = .ok vc) :
    ∃ va vb : Int,
      evalPureInt fnEnv env a = .ok va ∧
      evalPureInt fnEnv env b = .ok vb ∧
      vc = .int (evalIntBinOp .lt va vb) := by
  unfold evalPureExpr at h
  simp only [evalExpr, bind, Except.bind] at h
  cases ha' : evalExpr fnEnv (fun _ => false) env {} a with
  | error _ => simp [ha', Except.map] at h
  | ok pa =>
    rcases pa with ⟨rva, sta⟩
    simp only [ha'] at h
    rw [evalExpr_eq_evalPureExpr hpb] at h
    cases hb' : evalPureExpr fnEnv env b with
    | error _ => simp [hb', Except.map] at h
    | ok rvb =>
      simp only [hb', Except.map] at h
      cases rva <;> cases rvb <;> simp [evalBinOp] at h
      rename_i va vb
      subst vc
      exact ⟨va, vb, by unfold evalPureInt evalPureExpr; rw [ha']; rfl,
        by unfold evalPureInt; rw [hb']; rfl, rfl⟩

private theorem evalPureInterval_selfGuard_idem {fnEnv : PureExprEnv} {env : Env}
    {lo1 hi1 lo2 hi2 : Expr}
    (hPLo2 : isPureExpr lo2 = true) (hPHi2 : isPureExpr hi2 = true)
    (hLo1Eq : lo1 = .select (.binOp .lt hi2 lo2) (.const 1) lo2)
    (hHi1Eq : hi1 = .select (.binOp .lt hi2 lo2) (.const 0) hi2)
    {vLo vHi : Int} :
    (evalPureInt fnEnv env (.select (.binOp .lt hi1 lo1) (.const 1) lo1) = .ok vLo ∧
     evalPureInt fnEnv env (.select (.binOp .lt hi1 lo1) (.const 0) hi1) = .ok vHi) ↔
    (evalPureInt fnEnv env lo1 = .ok vLo ∧ evalPureInt fnEnv env hi1 = .ok vHi) := by
  have hPLo1 : isPureExpr lo1 = true := by rw [hLo1Eq]; simp [isPureExpr, hPLo2, hPHi2]
  have hPHi1 : isPureExpr hi1 = true := by rw [hHi1Eq]; simp [isPureExpr, hPLo2, hPHi2]
  have hInner : ∀ {a b : Int},
      evalPureInt fnEnv env lo1 = .ok a → evalPureInt fnEnv env hi1 = .ok b →
      (a = 1 ∧ b = 0) ∨ a ≤ b := by
    intro a b ha hb
    rw [hLo1Eq] at ha; rw [hHi1Eq] at hb
    obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo2 ha
    obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi2 hb
    rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
    obtain ⟨vh, vl, hvh, hvl, rfl⟩ := evalPureExpr_lt_inv hPLo2 hvc1
    by_cases hlt : vh < vl
    · have hTr : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = true := by
        simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
      rcases hBr1 with ⟨_, h1⟩ | ⟨hF, _⟩
      · rcases hBr2 with ⟨_, h0⟩ | ⟨hF, _⟩
        · rw [evalPureInt_const] at h1 h0; cases h1; cases h0; exact Or.inl ⟨rfl, rfl⟩
        · rw [hTr] at hF; cases hF
      · rw [hTr] at hF; cases hF
    · have hFl : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = false := by
        simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
      rcases hBr1 with ⟨hT, _⟩ | ⟨_, hLo'⟩
      · rw [hFl] at hT; cases hT
      · rcases hBr2 with ⟨hT, _⟩ | ⟨_, hHi'⟩
        · rw [hFl] at hT; cases hT
        · rw [hvl, Except.ok.injEq] at hLo'; subst a
          rw [hvh, Except.ok.injEq] at hHi'; subst b
          exact Or.inr (by omega)
  constructor
  · rintro ⟨h1, h2⟩
    obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo1 h1
    obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi1 h2
    rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
    obtain ⟨vh, vl, hvh, hvl, rfl⟩ := evalPureExpr_lt_inv hPLo1 hvc1
    rcases hInner hvl hvh with ⟨rfl, rfl⟩ | hLe
    · have hTr : (RuntimeVal.int (evalIntBinOp .lt 0 1)).isTruthy = true := by decide
      rcases hBr1 with ⟨_, h1'⟩ | ⟨hF, _⟩
      · rcases hBr2 with ⟨_, h0'⟩ | ⟨hF, _⟩
        · rw [evalPureInt_const] at h1' h0'; cases h1'; cases h0'; exact ⟨hvl, hvh⟩
        · rw [hTr] at hF; cases hF
      · rw [hTr] at hF; cases hF
    · have hFl : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = false := by
        have hN : ¬ (vh < vl) := by omega
        simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hN]
      rcases hBr1 with ⟨hT, _⟩ | ⟨_, hLo'⟩
      · rw [hFl] at hT; cases hT
      · rcases hBr2 with ⟨hT, _⟩ | ⟨_, hHi'⟩
        · rw [hFl] at hT; cases hT
        · exact ⟨hLo', hHi'⟩
  · rintro ⟨h1, h2⟩
    have hLt : evalPureInt fnEnv env (.binOp .lt hi1 lo1) = .ok (evalIntBinOp .lt vHi vLo) :=
      evalPureInt_binOp (op := .lt) hPLo1 h2 h1
    have hS1 := evalPureInt_select (c := .binOp .lt hi1 lo1) (t := .const 1) (f := lo1) rfl hPLo1 hLt
    have hS2 := evalPureInt_select (c := .binOp .lt hi1 lo1) (t := .const 0) (f := hi1) rfl hPHi1 hLt
    rcases hInner h1 h2 with ⟨rfl, rfl⟩ | hLe
    · have hTr : (evalIntBinOp .lt 0 1 != 0) = true := by decide
      simp only [hTr, ↓reduceIte, evalPureInt_const] at hS1 hS2
      exact ⟨hS1, hS2⟩
    · have hFl : (evalIntBinOp .lt vHi vLo != 0) = false := by
        have hN : ¬ (vHi < vLo) := by omega
        simp [evalIntBinOp, ofBool, hN]
      simp only [hFl, Bool.false_eq_true, ↓reduceIte] at hS1 hS2
      exact ⟨hS1.trans h1, hS2.trans h2⟩

private theorem evalPureInterval_stripIdemEmptyGuard {fnEnv : PureExprEnv} {env : Env} :
    ∀ (fuel : Nat) {iv : IntervalExpr} {oi : Option Int × Option Int},
      isPureIntervalExpr iv = true →
      (evalPureInterval fnEnv env iv = .ok oi ↔
       evalPureInterval fnEnv env (stripIdemEmptyGuardAux fuel iv) = .ok oi) ∧
      isPureIntervalExpr (stripIdemEmptyGuardAux fuel iv) = true
  | 0, iv, _, hp => ⟨Iff.rfl, hp⟩
  | fuel + 1, iv, oi, hp => by
    unfold stripIdemEmptyGuardAux
    cases hM1 : isSelfEmptyGuard? iv with
    | none => exact ⟨Iff.rfl, hp⟩
    | some p1 =>
      rcases p1 with ⟨lo1, hi1⟩
      dsimp only
      obtain ⟨hPLo1, hPHi1, hIvEq⟩ := isSelfEmptyGuard?_pure_endpoints hp hM1
      have hp1 : isPureIntervalExpr ⟨some lo1, some hi1⟩ = true := by
        simp [isPureIntervalExpr, isPureOptExpr, hPLo1, hPHi1]
      cases hM2 : isSelfEmptyGuard? ⟨some lo1, some hi1⟩ with
      | none => exact ⟨Iff.rfl, hp⟩
      | some p2 =>
        rcases p2 with ⟨lo2, hi2⟩
        obtain ⟨hPLo2, hPHi2, hIv1Eq⟩ := isSelfEmptyGuard?_pure_endpoints hp1 hM2
        have hLo1Eq : lo1 = .select (.binOp .lt hi2 lo2) (.const 1) lo2 :=
          Option.some.inj (congrArg IntervalExpr.min hIv1Eq)
        have hHi1Eq : hi1 = .select (.binOp .lt hi2 lo2) (.const 0) hi2 :=
          Option.some.inj (congrArg IntervalExpr.max hIv1Eq)
        obtain ⟨hIH, hpIH⟩ := evalPureInterval_stripIdemEmptyGuard fuel (iv := ⟨some lo1, some hi1⟩) (oi := oi) hp1
        refine ⟨Iff.trans ?_ hIH, hpIH⟩
        rcases oi with ⟨lo?, hi?⟩
        rw [evalPureInterval_iff, evalPureInterval_iff, hIvEq]
        cases lo? with
        | none => simp [OptEndpointEval]
        | some vLo =>
          cases hi? with
          | none => simp [OptEndpointEval]
          | some vHi =>
            exact evalPureInterval_selfGuard_idem hPLo2 hPHi2 hLo1Eq hHi1Eq

private theorem evalDimExpr_of_dimExprEquiv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dB dA : DimExpr} {defStride defFold : Int} {dv : DimVal} {st' : RuntimeState}
    (hpB : isPureDimExpr dB = true) (hpA : isPureDimExpr dA = true)
    (hEq : dimExprEquiv dB dA = true) :
    evalDimExpr fnEnv td env st dB defStride defFold = .ok (dv, st') ↔
    evalDimExpr fnEnv td env st dA defStride defFold = .ok (dv, st') := by
  simp only [dimExprEquiv, intervalExprEquiv, Bool.and_eq_true] at hEq
  have hBndEq := intervalExprBeq_eq_true_imp hEq.1.1
  have hStrEq := optExprBeq_eq_true_imp hEq.1.2
  have hFldEq := optExprBeq_eq_true_imp hEq.2
  simp only [isPureDimExpr, Bool.and_eq_true] at hpB hpA
  have hBndIff : ∀ (oi : Option Int × Option Int),
      evalPureInterval fnEnv env dB.bounds = .ok oi ↔ evalPureInterval fnEnv env dA.bounds = .ok oi := by
    intro oi
    have h1 := (evalPureInterval_stripIdemEmptyGuard 16 (fnEnv := fnEnv) (env := env) (iv := dB.bounds) (oi := oi) hpB.1.1).1
    have h2 := (evalPureInterval_stripIdemEmptyGuard 16 (fnEnv := fnEnv) (env := env) (iv := dA.bounds) (oi := oi) hpA.1.1).1
    rw [h1, hBndEq, ← h2]
  have hPureIv : ∀ (iv : IntervalExpr), isPureIntervalExpr iv = true →
      ∀ (ival : Interval) (st1 : RuntimeState),
      (evalIntervalExpr fnEnv td env st iv = .ok (ival, st1) ↔
       evalPureInterval fnEnv env iv = .ok (some ival.min, some ival.max) ∧ st1 = st) := by
    intro iv hpv ival st1
    rcases iv with ⟨min?, max?⟩; rcases ival with ⟨lo, hi⟩
    cases min? with
    | none => simp [evalIntervalExpr, evalPureInterval_iff, OptEndpointEval]
    | some loE =>
      cases max? with
      | none => simp [evalIntervalExpr, evalPureInterval_iff, OptEndpointEval]
      | some hiE =>
        simp only [isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hpv
        simp only [evalIntervalExpr, bind, Except.bind, evalPureInterval_iff, OptEndpointEval]
        constructor
        · intro h
          cases h1 : evalIntExpr fnEnv td env st loE with
          | error _ => rw [h1] at h; cases h
          | ok p1 =>
            rcases p1 with ⟨v1, s1⟩; rw [h1] at h; dsimp only at h
            obtain ⟨hp1, hs1⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hpv.1).mp h1
            subst s1
            cases h2 : evalIntExpr fnEnv td env st hiE with
            | error _ => simp [h2] at h
            | ok p2 =>
              rcases p2 with ⟨v2, s2⟩
              simp only [h2, Except.ok.injEq, Prod.mk.injEq, Interval.mk.injEq] at h
              rcases h with ⟨⟨rfl, rfl⟩, rfl⟩
              obtain ⟨hp2, hs2⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hpv.2).mp h2
              exact ⟨⟨hp1, hp2⟩, hs2⟩
        · rintro ⟨⟨hp1, hp2⟩, rfl⟩
          have h1 := (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st1) hpv.1).mpr ⟨hp1, rfl⟩
          have h2 := (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st1) hpv.2).mpr ⟨hp2, rfl⟩
          simp [h1, h2]
  have hStep : ∀ (d : DimExpr), isPureIntervalExpr d.bounds = true →
      (evalDimExpr fnEnv td env st d defStride defFold = .ok (dv, st') ↔
       (∃ (lo hi : Int) (st₂ : RuntimeState) (strV fldV : Int),
         evalPureInterval fnEnv env d.bounds = .ok (some lo, some hi) ∧
         evalOptIntExpr fnEnv td env st d.stride defStride = .ok (strV, st₂) ∧
         evalOptIntExpr fnEnv td env st₂ d.foldFactor defFold = .ok (fldV, st') ∧
         dv = ⟨lo, hi, strV, fldV⟩)) := by
    intro d hpd
    unfold evalDimExpr
    simp only [bind, Except.bind]
    constructor
    · intro h
      cases h1 : evalIntervalExpr fnEnv td env st d.bounds with
      | error _ => rw [h1] at h; cases h
      | ok p1 =>
        rcases p1 with ⟨ival, st₁⟩; rw [h1] at h; dsimp only at h
        obtain ⟨hEv, hs1⟩ := (hPureIv d.bounds hpd ival st₁).mp h1
        subst st₁
        cases h2 : evalOptIntExpr fnEnv td env st d.stride defStride with
        | error _ => simp [h2] at h
        | ok p2 =>
          rcases p2 with ⟨strV, st₂⟩; rw [h2] at h; dsimp only at h
          cases h3 : evalOptIntExpr fnEnv td env st₂ d.foldFactor defFold with
          | error _ => simp [h3] at h
          | ok p3 =>
            rcases p3 with ⟨fldV, st₃⟩
            simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl⟩
            exact ⟨ival.min, ival.max, st₂, strV, fldV, hEv, rfl, h3, rfl⟩
    · rintro ⟨lo, hi, st₂, strV, fldV, hEv, h2, h3, rfl⟩
      have h1 := (hPureIv d.bounds hpd ⟨lo, hi⟩ st).mpr ⟨hEv, rfl⟩
      simp [h1, h2, h3]
  rw [hStep dB hpB.1.1, hStep dA hpA.1.1, hStrEq, hFldEq]
  constructor
  · rintro ⟨lo, hi, st₂, strV, fldV, hEv, h2, h3, hdv⟩
    exact ⟨lo, hi, st₂, strV, fldV, (hBndIff (some lo, some hi)).mp hEv, h2, h3, hdv⟩
  · rintro ⟨lo, hi, st₂, strV, fldV, hEv, h2, h3, hdv⟩
    exact ⟨lo, hi, st₂, strV, fldV, (hBndIff (some lo, some hi)).mpr hEv, h2, h3, hdv⟩

private theorem evalDimExprs_foldlM_of_dimExprListEquiv {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {defStride defFold : Int} :
    ∀ {dimsB dimsA : List DimExpr} {acc : List DimVal} {st : RuntimeState}
      {rawDims : List DimVal} {st' : RuntimeState},
      dimsB.all isPureDimExpr = true →
      dimsA.all isPureDimExpr = true →
      dimExprListEquiv dimsB dimsA = true →
      (dimsB.foldlM (fun (p : List DimVal × RuntimeState) d => do
          let (dv, s') ← evalDimExpr fnEnv td env p.2 d defStride defFold
          .ok (p.1 ++ [dv], s')) (acc, st) = .ok (rawDims, st') ↔
       dimsA.foldlM (fun (p : List DimVal × RuntimeState) d => do
          let (dv, s') ← evalDimExpr fnEnv td env p.2 d defStride defFold
          .ok (p.1 ++ [dv], s')) (acc, st) = .ok (rawDims, st'))
  | [], [], _, _, _, _, _, _, _ => Iff.rfl
  | _ :: _, [], _, _, _, _, _, _, h => by simp [dimExprListEquiv] at h
  | [], _ :: _, _, _, _, _, _, _, h => by simp [dimExprListEquiv] at h
  | dB :: rB, dA :: rA, acc, st, rawDims, st', hpB, hpA, hEq => by
    simp only [List.all_cons, Bool.and_eq_true] at hpB hpA
    simp only [dimExprListEquiv, Bool.and_eq_true] at hEq
    simp only [List.foldlM_cons, bind, Except.bind]
    constructor
    · intro h
      cases h1 : evalDimExpr fnEnv td env st dB defStride defFold with
      | error _ => rw [h1] at h; cases h
      | ok p1 =>
        rcases p1 with ⟨dv, st₁⟩; rw [h1] at h
        have h1' := (evalDimExpr_of_dimExprEquiv hpB.1 hpA.1 hEq.1).mp h1
        rw [h1']
        exact (evalDimExprs_foldlM_of_dimExprListEquiv hpB.2 hpA.2 hEq.2).mp h
    · intro h
      cases h1 : evalDimExpr fnEnv td env st dA defStride defFold with
      | error _ => rw [h1] at h; cases h
      | ok p1 =>
        rcases p1 with ⟨dv, st₁⟩; rw [h1] at h
        have h1' := (evalDimExpr_of_dimExprEquiv hpB.1 hpA.1 hEq.1).mpr h1
        rw [h1']
        exact (evalDimExprs_foldlM_of_dimExprListEquiv hpB.2 hpA.2 hEq.2).mpr h

theorem evalDimExprs_of_dimExprListEquiv {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {dimsB dimsA : List DimExpr} {st : RuntimeState} {defStride defFold : Int}
    {rawDims : List DimVal} {st' : RuntimeState}
    (hpB : dimsB.all isPureDimExpr = true)
    (hpA : dimsA.all isPureDimExpr = true)
    (hEq : dimExprListEquiv dimsB dimsA = true) :
    evalDimExprs fnEnv td env st dimsB defStride defFold = .ok (rawDims, st') ↔
    evalDimExprs fnEnv td env st dimsA defStride defFold = .ok (rawDims, st') :=
  evalDimExprs_foldlM_of_dimExprListEquiv hpB hpA hEq

/-- Unpack `checkInPlaceCompat = some kind` into its exact semantic obligations. -/
theorem checkInPlaceCompat_inv {storageA storageB : MemoryType} {esA esB : Expr}
    {dimsA dimsB : List DimExpr} {shadowed : List Var} {kind : InPlaceKind}
    (h : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed = some kind) :
    storageA = storageB ∧ esA = esB ∧
    isPureExpr esA = true ∧ dimsA.all isPureDimExpr = true ∧ dimsB.all isPureDimExpr = true ∧
    exprMentionsAnyVar shadowed esA = false ∧
    dimsA.any (dimExprMentionsAny shadowed) = false ∧
    dimsB.any (dimExprMentionsAny shadowed) = false ∧
    match kind with
    | .clone => dimsA.all (fun d => d.stride.isNone) = true ∧ dimExprListEquiv dimsB dimsA = true
    | .crop bounds =>
      bounds = dimsB.map (·.bounds) ∧ dimsA.length = dimsB.length ∧
      (∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true) := by
  unfold checkInPlaceCompat at h
  split at h
  · rename_i hPre
    simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hPre
    rcases hPre with ⟨⟨⟨⟨⟨⟨⟨hSt, hEsB⟩, hPEs⟩, hPDA⟩, hPDB⟩, hShEs⟩, hShDA⟩, hShDB⟩
    have hEsEq := exprBeq_eq_true_imp hEsB
    refine ⟨hSt, hEsEq, hPEs, hPDA, hPDB, hShEs, hShDA, hShDB, ?_⟩
    split at h
    · rename_i hCl
      simp only [Option.some.injEq] at h; subst kind
      simp only [Bool.and_eq_true] at hCl
      exact ⟨hCl.1, hCl.2⟩
    · split at h
      · rename_i hCr
        simp only [Option.some.injEq] at h; subst kind
        simp only [Bool.and_eq_true, beq_iff_eq] at hCr
        refine ⟨rfl, hCr.1, fun i hi dA dB hdA hdB => ?_⟩
        rw [List.all_eq_true] at hCr
        have hZipLt : i < (dimsA.zip dimsB).length := by rw [List.length_zip, hCr.1, Nat.min_self]; exact hCr.1 ▸ hi
        have hZipMem : (dA, dB) ∈ dimsA.zip dimsB := by
          have hGet : (dimsA.zip dimsB)[i] = (dA, dB) := by
            rw [List.getElem_zip]
            exact Prod.ext
              (Option.some.inj ((List.getElem?_eq_getElem hi).symm.trans hdA))
              (Option.some.inj ((List.getElem?_eq_getElem (hCr.1 ▸ hi)).symm.trans hdB))
          rw [← hGet]; exact List.getElem_mem hZipLt
        exact hCr.2 (dA, dB) hZipMem
      · cases h
  · cases h

theorem tryAliasTarget_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig : Env} :
    ∀ {s s' : Stmt} {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      AllCallsInSpec spec s →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
        envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt s' (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (stOrig' : RuntimeState),
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExtExcept idA stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .allocate symB storageB esB dimsB bodyB, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_allocate] at hCalls
    unfold tryAliasTarget at hTry; dsimp only at hTry
    split at hTry
    · rename_i s0 hDir
      simp only [Option.some.injEq] at hTry; subst s'
      split at hDir
      · rename_i hNotIn
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hNotIn
        have hSymBNotA := varIn_eq_false.mp hNotIn.1
        cases hComp : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
        | none => rw [hComp] at hDir; cases hDir
        | some kind =>
          rw [hComp] at hDir
          obtain ⟨hStEq, hEsEq, hPEsA, hPDA, hPDB, hShEs, hShDA, hShDB, hKind⟩ := checkInPlaceCompat_inv hComp
          subst storageB; subst esB
          have hAgUnsh : ∀ v, v ∉ shadowed → envOpt v = envAOpt v ∧ envOrig v = envAOrig v := hInv.unshadowed_eq
          have hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esA = .ok (esValA, stOpt) := by
            rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt (env₂ := envAOpt) (fun v hv => by
              have hN : v ∉ shadowed := fun hm => by
                unfold exprMentionsAnyVar at hShEs
                have : shadowed.any (fun w => exprMentionsVar w esA) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
                rw [this] at hShEs; cases hShEs
              exact (hAgUnsh v hN).1)]
            exact hInv.esA_eval_opt stOpt
          have hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esA = .ok (esValA, stOrig) := by
            rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (env₂ := envAOrig) (fun v hv => by
              have hN : v ∉ shadowed := fun hm => by
                unfold exprMentionsAnyVar at hShEs
                have : shadowed.any (fun w => exprMentionsVar w esA) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
                rw [this] at hShEs; cases hShEs
              exact (hAgUnsh v hN).2)]
            exact hInv.esA_eval_orig stOrig
          have hDAOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt) := by
            rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (env₂ := envAOpt) (fun v hv => by
              have hN : v ∉ shadowed := fun hm => by
                rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
                have : dimsA.any (dimExprMentionsAny shadowed) = true :=
                  List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
                rw [this] at hShDA; cases hShDA
              exact (hAgUnsh v hN).1)]
            exact hInv.dimsA_eval_opt stOpt
          have hDAOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOrig) := by
            rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (env₂ := envAOrig) (fun v hv => by
              have hN : v ∉ shadowed := fun hm => by
                rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
                have : dimsA.any (dimExprMentionsAny shadowed) = true :=
                  List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
                rw [this] at hShDA; cases hShDA
              exact (hAgUnsh v hN).2)]
            exact hInv.dimsA_eval_orig stOrig
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          cases kind with
          | clone =>
            dsimp only at hDir
            split at hDir
            · rename_i hChkB
              simp only [Option.some.injEq] at hDir; subst s0
              rcases hKind with ⟨hStrNone, hDimsBEquiv⟩
              cases hEv with
              | cloneBuffer hLOpt hBodyOpt =>
                rename_i srcOpt
                have hSrcEq : srcOpt = bufAOpt := Option.some.inj
                  (hLOpt.symm.trans (by simp [Env.lookupBuf, hInv.env_symA.1, RuntimeVal.asBuf?]))
                subst srcOpt
                have hStrOne := evalDimExprs_stride_one_of_isNone hPDA hStrNone hDAOpt
                have hDropEq : dropTrailingBroadcasts rawDimsA = rawDimsA :=
                  dropTrailingBroadcasts_of_all_nonzero (fun d hd => by rw [hStrOne d hd]; omega)
                rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
                have hBkOpt : bufAOpt.backing = .alloc idA := by rw [hInv.bufA_opt_val]
                have hMeta : bufAOpt.elemSize = bufBOrig.elemSize ∧
                    bufAOpt.dims = bufBOrig.dims ∧ bufAOpt.coordMap = bufBOrig.coordMap := by
                  have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsA)
                      (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length) := by
                    unfold Heap.alloc at hAllocOrig
                    have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
                    have h1 := (Prod.mk.inj hAllocOrig).1
                    rw [← h2, ← h1]
                  rw [hInv.bufA_opt_val, hB2]; exact ⟨rfl, rfl, rfl⟩
                have hRange : BufCoordMapInRange bufAOpt := hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1
                have hNb : ∀ d ∈ bufAOpt.dims, d.stride ≠ 0 := by
                  rw [hInv.bufA_opt_val, hDropEq]; intro d hd; rw [hStrOne d hd]; omega
                obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig
                  hBkOpt hMeta hRange hNb (Or.inl rfl)
                obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
                  checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkB hP1 hBodyOpt
                obtain ⟨hStDrop, hExtDrop⟩ := stateRel_drop_idA_free_idB hStBody hMask' hExtBody
                  hInv.st_rel.1.n0_le_orig hIdBEq (heapMetaPreserved_length_le hMOrigAlloc)
                have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idB) :=
                  heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hM2Body) (by rw [hIdBEq])
                refine ⟨fun id => if id == idA then none else φ' id,
                  { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idB },
                  ?_, hStDrop, hExtDrop, hM1Body, hM2All⟩
                exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
                  (by rw [hFn]; exact hEsOrig)
                  (by rw [hFn]; exact (evalDimExprs_of_dimExprListEquiv hPDB hPDA hDimsBEquiv).mpr hDAOrig)
                  hInv.esA_ge hInv.dimsA_ok hAllocOrig hBodyOrig
            · cases hDir
          | crop bounds =>
            dsimp only at hDir
            split at hDir
            · rename_i hChkB
              simp only [Option.some.injEq] at hDir; subst s0
              rcases hKind with ⟨hBndEq, hLenEq, hDimCompat⟩; subst bounds
              cases hEv with
              | cropBuffer hLOpt hEvBndOpt hBodyOpt =>
                rename_i st1Opt srcOpt evBnds
                have hSrcEq : srcOpt = bufAOpt := Option.some.inj
                  (hLOpt.symm.trans (by simp [Env.lookupBuf, hInv.env_symA.1, RuntimeVal.asBuf?]))
                subst srcOpt
                have hPBnd : (dimsB.map (·.bounds)).all isPureIntervalExpr = true := by
                  rw [List.all_eq_true]; intro iv hiv
                  rw [List.mem_map] at hiv; rcases hiv with ⟨de, hde, rfl⟩
                  have hp := (List.all_eq_true.mp hPDB) de hde
                  simp only [isPureDimExpr, Bool.and_eq_true] at hp; exact hp.1.1
                have hSt1Eq : st1Opt = stOpt := by
                  have hR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true)
                    (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig)
                    hPBnd hInv.env_rel.val_rel
                  rw [hEvBndOpt] at hR
                  cases h2 : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOrig stOrig (dimsB.map (·.bounds)) with
                  | error _ => rw [h2] at hR; cases hR
                  | ok p2 => rw [h2] at hR; exact hR.2.1
                subst st1Opt
                have hShB : ∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
                    dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true := by
                  intro dB hdB
                  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdB
                  have hiA : i < dimsA.length := hLenEq.symm ▸ hi
                  have hC := hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                  unfold checkDimCropCompat at hC
                  simp only [Bool.and_eq_true] at hC
                  rcases hC with ⟨⟨⟨⟨_, _⟩, hStrB⟩, hFlB⟩, hM⟩
                  refine ⟨hStrB, hFlB, ?_, ?_⟩
                  · cases h1 : dimsA[i].bounds.min <;> cases h2 : dimsA[i].bounds.max <;>
                    cases h3 : dimsB[i].bounds.min <;> cases h4 : dimsB[i].bounds.max <;>
                    simp [h1, h2, h3, h4] at hM ⊢
                  · cases h1 : dimsA[i].bounds.min <;> cases h2 : dimsA[i].bounds.max <;>
                    cases h3 : dimsB[i].bounds.min <;> cases h4 : dimsB[i].bounds.max <;>
                    simp [h1, h2, h3, h4] at hM ⊢
                obtain ⟨rawDimsB, hDBOpt, hEvBndsEq, _⟩ :=
                  evalDimExprs_of_evalOptIntervalList_crop rtEnv.exprFns (fun _ => true) envOpt stOpt
                    hShB (List.all_eq_true.mp hPDB) hEvBndOpt
                have hDBR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
                  (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDB hInv.env_rel.val_rel
                rw [hDBOpt] at hDBR
                cases hDBOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dimsB 1 DimVal.unfolded with
                | error _ => rw [hDBOrig] at hDBR; cases hDBR
                | ok pDB =>
                  rcases pDB with ⟨rawDimsBOrig, stDBOrig⟩
                  rw [hDBOrig] at hDBR; rcases hDBR with ⟨hDBEq, _, hSDB⟩; subst stDBOrig; subst rawDimsBOrig
                  obtain ⟨hLenA, hGetA⟩ := evalDimExprs_getElem? rtEnv.exprFns (fun _ => true) envOpt stOpt
                    (List.all_eq_true.mp hPDA) hDAOpt
                  obtain ⟨hLenB, hGetB⟩ := evalDimExprs_getElem? rtEnv.exprFns (fun _ => true) envOpt stOpt
                    (List.all_eq_true.mp hPDB) hDBOpt
                  have hSubIdx : ∀ (i : Nat) (dA dB : DimVal), rawDimsA[i]? = some dA → rawDimsB[i]? = some dB →
                      dA.stride = 1 ∧ dA.foldFactor = DimVal.unfolded ∧
                      dB.stride = 1 ∧ dB.foldFactor = DimVal.unfolded ∧
                      dA.min ≤ dB.min ∧ dB.min ≤ dB.max ∧ dB.max ≤ dA.max := by
                    intro i dA dB hdA hdB
                    have hiA : i < dimsA.length := hLenA ▸ (List.getElem?_eq_some_iff.mp hdA).1
                    have hiB : i < dimsB.length := hLenEq ▸ hiA
                    exact checkDimCropCompat_eval
                      ((List.all_eq_true.mp hPDA) dimsA[i] (List.getElem_mem hiA))
                      ((List.all_eq_true.mp hPDB) dimsB[i] (List.getElem_mem hiB))
                      (hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hiB))
                      (hGetA i dimsA[i] dA (List.getElem?_eq_getElem hiA) hdA)
                      (hGetB i dimsB[i] dB (List.getElem?_eq_getElem hiB) hdB)
                  have hDropA : dropTrailingBroadcasts rawDimsA = rawDimsA :=
                    dropTrailingBroadcasts_of_all_nonzero (fun d hd => by
                      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                      have hiB : i < rawDimsB.length := by omega
                      have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)
                      omega)
                  have hDropB : dropTrailingBroadcasts rawDimsB = rawDimsB :=
                    dropTrailingBroadcasts_of_all_nonzero (fun d hd => by
                      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                      have hiA : i < rawDimsA.length := by omega
                      have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                      omega)
                  have hDimsBOk : (dropTrailingBroadcasts rawDimsB).all (fun d => decide (d.allocExtent ≥ 0)) = true := by
                    rw [hDropB, List.all_eq_true]; intro d hd
                    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                    have hiA : i < rawDimsA.length := by omega
                    have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                    simp only [DimVal.allocExtent, DimVal.extent, hS.2.2.2.1, DimVal.unfolded, decide_eq_true_eq]
                    omega
                  have hCropEq : bufAOpt.cropBuffer evBnds = { bufAOpt with dims := rawDimsB } := by
                    rw [hEvBndsEq]
                    apply cropBuffer_of_subbox (by rw [hInv.bufA_opt_val, hDropA]; dsimp only; omega)
                    intro i dA dB hdA hdB
                    rw [hInv.bufA_opt_val, hDropA] at hdA
                    have hS := hSubIdx i dA dB hdA hdB
                    exact ⟨by omega, by omega, hS.2.2.2.2.1, hS.2.2.2.2.2.1, hS.2.2.2.2.2.2⟩
                  rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsB) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
                  have hBkOpt : (bufAOpt.cropBuffer evBnds).backing = .alloc idA := by
                    rw [hCropEq, hInv.bufA_opt_val]
                  have hMeta : (bufAOpt.cropBuffer evBnds).elemSize = bufBOrig.elemSize ∧
                      (bufAOpt.cropBuffer evBnds).dims = bufBOrig.dims ∧
                      (bufAOpt.cropBuffer evBnds).coordMap = bufBOrig.coordMap := by
                    have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsB)
                        (CoordMap.identity (dropTrailingBroadcasts rawDimsB).length) := by
                      unfold Heap.alloc at hAllocOrig
                      have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
                      have h1 := (Prod.mk.inj hAllocOrig).1
                      rw [← h2, ← h1]
                    rw [hCropEq, hInv.bufA_opt_val, hDropA, hB2, hDropB]
                    exact ⟨rfl, rfl, by rw [show rawDimsA.length = rawDimsB.length by omega]⟩
                  have hRange : BufCoordMapInRange (bufAOpt.cropBuffer evBnds) :=
                    bufCoordMapInRange_cropBuffer (hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1) evBnds
                  have hNb : ∀ d ∈ (bufAOpt.cropBuffer evBnds).dims, d.stride ≠ 0 := by
                    rw [hCropEq]; dsimp only; intro d hd
                    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                    have hiA : i < rawDimsA.length := by omega
                    have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                    omega
                  have hCompatDims : (dropTrailingBroadcasts rawDimsA).length = (dropTrailingBroadcasts rawDimsB).length ∧
                      (∀ d ∈ dropTrailingBroadcasts rawDimsA, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
                      (∀ d ∈ dropTrailingBroadcasts rawDimsB, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) := by
                    rw [hDropA, hDropB]
                    refine ⟨by omega, fun d hd => ?_, fun d hd => ?_⟩
                    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                      have hiB : i < rawDimsB.length := by omega
                      have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)
                      exact ⟨by omega, by rw [hS.2.1, DimVal.unfolded]; omega⟩
                    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                      have hiA : i < rawDimsA.length := by omega
                      have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                      exact ⟨by omega, by rw [hS.2.2.2.1, DimVal.unfolded]; omega⟩
                  obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig
                    hBkOpt hMeta hRange hNb (Or.inr hCompatDims)
                  obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
                    checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkB hP1 hBodyOpt
                  obtain ⟨hStDrop, hExtDrop⟩ := stateRel_drop_idA_free_idB hStBody hMask' hExtBody
                    hInv.st_rel.1.n0_le_orig hIdBEq (heapMetaPreserved_length_le hMOrigAlloc)
                  have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idB) :=
                    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hM2Body) (by rw [hIdBEq])
                  refine ⟨fun id => if id == idA then none else φ' id,
                    { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idB },
                    ?_, hStDrop, hExtDrop, hM1Body, hM2All⟩
                  exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
                    (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDBOrig)
                    hInv.esA_ge hDimsBOk hAllocOrig hBodyOrig
            · cases hDir
      · cases hDir
    · -- Recursive fallthrough through an intervening `allocate symB` wrapper
      split at hTry; · cases hTry
      rename_i hSymBNeA
      have hSymBNeA' : symB ≠ symA := fun hEq => hSymBNeA (by simp [hEq])
      rw [Option.map_eq_some_iff] at hTry
      rcases hTry with ⟨bodyB', hTryB, rfl⟩
      generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
      cases hEv with
      | allocate_fail _ _ _ => cases hOutEq
      | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
        rename_i st1Opt st2Opt esV rawDims idX bXOpt hXOpt outBody
        cases outBody with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
        | ok stBodyOpt =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
          subst stOpt'
          have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_rel.val_rel
          rw [hEsOpt] at hEsR
          cases hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esB with
          | error _ => rw [hEsOrig] at hEsR; cases hEsR
          | ok pEs =>
            rcases pEs with ⟨esOrig, st1Orig⟩
            rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
            have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
              (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel
            rw [hDimsOpt] at hDR
            cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dimsB 1 DimVal.unfolded with
            | error _ => rw [hDOrig] at hDR; cases hDR
            | ok pD =>
              rcases pD with ⟨dimsOrig, st2Orig⟩
              rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst rawDims
              set rOrig := stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storageB
              have hAS := heapRel_alloc_sync hInv.st_rel.1 (dropTrailingBroadcasts dimsOrig) esOrig storageB
              rw [hAllocOpt] at hAS
              rcases hAS with ⟨hHAlloc, hExtAlloc, hM1Alloc, hM2Alloc, hBufRel, _⟩
              have hIdXEq : idX = ⟨stOpt.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
              have hIdXVal : idX.id = stOpt.heap.allocs.length := by rw [hIdXEq]
              have hIdALt : idA.id < stOpt.heap.allocs.length := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
              have hNeA : idX ≠ idA := by intro h; rw [h] at hIdXVal; omega
              have hBkX : bXOpt.backing = .alloc idX := by
                unfold Heap.alloc at hAllocOpt
                have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1
                have h1 := (Prod.mk.inj hAllocOpt).1; rw [← h2, ← h1]
              have hRangeX : BufCoordMapInRange bXOpt := by
                have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts dimsOrig) esOrig storageB
                rw [hAllocOpt] at h; exact h
              have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
                  envAOpt envAOrig (aliasesA.filter (· != symB)) (symB :: shadowed)
                  (fun id => if id == idX then some rOrig.1 else φ id)
                  { stOpt with heap := hXOpt } { stOrig with heap := rOrig.2.2 }
                  (envOpt.set symB (.buf bXOpt)) (envOrig.set symB (.buf rOrig.2.1)) := {
                st_rel := ⟨hHAlloc, hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩
                env_rel := by
                  have hStep := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh hExtAlloc hM1Alloc hInv.env_rel
                  have hSet := envRel_set_buf_unmasked hStep symB hBufRel (fun _ _ _ => trivial) hRangeX
                    (fun id _ hBk hLt _ => by rw [hBkX, BufBacking.alloc.injEq] at hBk; subst id; rw [hIdXVal] at hLt; have := hInv.st_rel.1.n0_le_opt; omega)
                  simpa using hSet
                n0_le_idA := hInv.n0_le_idA
                phi_idA := by simp [beq_false_of_ne (Ne.symm hNeA), hInv.phi_idA]
                symA_in_shadowed := List.mem_cons_of_mem _ hInv.symA_in_shadowed
                bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
                esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok
                allocA_live := by
                  obtain ⟨aA, hGA, hAlA, hDA, hEA, hSA⟩ := hInv.allocA_live
                  obtain ⟨aA', hGA', hDA', hEA', hSA', hAlA'⟩ := hM1Alloc idA aA hGA
                  exact ⟨aA', hGA', hAlA'.trans hAlA, hDA'.trans hDA, hEA'.trans hEA, hSA'.trans hSA⟩
                esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
                esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
                env_symA := by rw [Env.set_ne _ _ (Ne.symm hSymBNeA'), Env.set_ne _ _ (Ne.symm hSymBNeA')]; exact hInv.env_symA
                unshadowed_eq := fun v hv => by
                  have hNe : v ≠ symB := fun h => hv (h ▸ List.mem_cons_self)
                  rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
                  exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm))
                idA_tracked := fun v rv hv hHas => by
                  by_cases hvs : v = symB
                  · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
                    simp only [ValHasAllocId, hBkX, BufBacking.alloc.injEq] at hHas
                    exact absurd hHas hNeA
                  · rw [Env.set_ne _ _ hvs] at hv
                    exact List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩
              }
              obtain ⟨φ', stBodyOrig, hBodyOrig, hStBody, hExtBody, hM1Body, hM2Body⟩ :=
                tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
              have hφX : φ' idX = some rOrig.1 := hExtBody.2.1 idX rOrig.1 hNeA (by simp)
              have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφX (by rw [hIdXVal]; exact hInv.st_rel.1.n0_le_opt)
              have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
              have hM1All := heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (by rw [hIdXVal])
              have hM2All := heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (Nat.le_refl _)
              have hExtAll : PhiExtExcept idA stOpt.heap stOrig.heap φ φ' := by
                refine ⟨hExtBody.1, fun id1 id2 hNe hφ => ?_, fun id1 id2 hφ => ?_⟩
                · have hLt := (hInv.st_rel.1.dom_lt id1 id2 hφ).1
                  have hNeX : id1 ≠ idX := fun h => by rw [h, hIdXVal] at hLt; omega
                  exact hExtBody.2.1 id1 id2 hNe (by simp [beq_false_of_ne hNeX, hφ])
                · rcases hExtBody.2.2 id1 id2 hφ with ⟨hNe, h1⟩ | ⟨hGe1, hGe2⟩
                  · by_cases hX : id1 = idX
                    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2
                      exact Or.inr ⟨by rw [hIdXVal], Nat.le_refl _⟩
                    · simp only [beq_false_of_ne hX, Bool.false_eq_true, ↓reduceIte] at h1
                      exact Or.inl ⟨hNe, h1⟩
                  · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1,
                      Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩
              refine ⟨φ', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive rOrig.1 }, ?_,
                ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩, hExtAll, hM1All, hM2All⟩
              exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
                (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig)
                hEsGe hDimsOk (rfl : stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storageB = (rOrig.1, rOrig.2.1, rOrig.2.2))
                hBodyOrig
  | .makeBuffer sym baseE? esE? dims body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_makeBuffer] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hNotBad
    simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hNotBad
    have hSymNeA : sym ≠ symA := hNotBad.1
    have hBaseNA : optExprMentionsAny aliasesA baseE? = false := Bool.eq_false_iff.mpr hNotBad.2
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
      rename_i st1Opt st2Opt st3Opt esV baseOpt? rawDims bufOpt
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_rel.val_rel
      rw [hEsOpt] at hEsR
      cases hEsOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esE? 0 with
      | error _ => rw [hEsOrig] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOrig, st1Orig⟩
        rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
        obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
          basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_rel baseE? baseOpt?
            hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOpt)
        subst st2Opt
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel
        rw [hDimsOpt] at hDR
        cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dims 1 DimVal.unfolded with
        | error _ => rw [hDOrig] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOrig, st3Orig⟩
          rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst rawDims
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esOrig dimsOrig (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOpt] at hMR
          cases hBuildOrig : buildMakeBufferVal baseOrig? esOrig dimsOrig with
          | error _ => rw [hBuildOrig] at hMR; cases hMR
          | ok bufOrig =>
            rw [hBuildOrig] at hMR
            have hValOrig : bufOrig.validate = true := by
              unfold BufferVal.validate at hValOpt ⊢; rw [← hMR.1, ← hMR.2.1]; exact hValOpt
            have hNoIdA : ¬ ValHasAllocId idA (.buf bufOpt) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOpt.1] at hp; cases hp
                | some be =>
                  rcases hBaseOpt with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idA rvu := by
                    intro u rvu hu hm hId
                    have hInA := hInv.idA_tracked u rvu hu hId
                    simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNA
                    have : aliasesA.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                    rw [this] at hBaseNA; cases hBaseNA
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idA be envOpt stOpt stOpt
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
                envAOpt envAOrig (aliasesA.filter (· != sym)) (sym :: shadowed) φ stOpt stOrig
                (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := {
              st_rel := hInv.st_rel
              env_rel := by
                have hSet := envRel_set_buf_unmasked hInv.env_rel sym hMR (fun _ _ _ => trivial)
                  (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                    rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                    · rw [hN] at hBk; cases hBk
                    · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
                simpa using hSet
              n0_le_idA := hInv.n0_le_idA, phi_idA := hInv.phi_idA
              symA_in_shadowed := List.mem_cons_of_mem _ hInv.symA_in_shadowed
              bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
              esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok, allocA_live := hInv.allocA_live
              esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
              esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
              env_symA := by rw [Env.set_ne _ _ (Ne.symm hSymNeA), Env.set_ne _ _ (Ne.symm hSymNeA)]; exact hInv.env_symA
              unshadowed_eq := fun v hv => by
                have hNe : v ≠ sym := fun h => hv (h ▸ List.mem_cons_self)
                rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
                exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm))
              idA_tracked := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA
                · rw [Env.set_ne _ _ hvs] at hv
                  exact List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩
            }
            obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
              tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
            have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
            refine ⟨φ', stOrig',
              .makeBuffer_ok (by rw [hFn]; exact hEsOrig) ?_ (by rw [hFn]; exact hDOrig) hBuildOrig hValOrig hBodyOrig,
              hSt', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOrig
            | some be => rcases hBaseOrig with ⟨bv, hbv, hEq⟩; exact ⟨bv, by rw [hFn]; exact hbv, hEq⟩
  | .cloneBuffer sym src body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cloneBuffer hLOpt hBodyOpt =>
      rename_i srcOpt
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) hLR.2.2.1
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_sound_to_spec hRef hP hCalls hTryB hInv1 hBodyOpt
        exact ⟨φ', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropBuffer] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cropBuffer hLOpt hBndOpt hBodyOpt =>
      rename_i st1Opt srcOpt evBnds
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel
      rw [hBndOpt] at hBR
      cases hBndOrig : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOrig stOrig bounds with
      | error _ => rw [hBndOrig] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOrig, st1Orig⟩
        rw [hBndOrig] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBnds
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBndsOrig)
            (fun id hBk => (backing_of_cropBuffer srcOpt evBndsOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropBuffer hLR.2.2.1 evBndsOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .cropBuffer hLOrig (by rw [hFn]; exact hBndOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropDim] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cropDim hLOpt hIvOpt hBodyOpt =>
      rename_i st1Opt srcOpt ivV
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) (srcOpt.dim dim).bounds hP.1 hInv.env_rel.val_rel
        rw [hIvOpt] at hIvR
        cases hIvOrig : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOrig stOrig bounds
            (srcOpt.dim dim).bounds with
        | error _ => rw [hIvOrig] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOrig, st1Orig⟩
          rw [hIvOrig] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivV
          rw [hDimEq] at hIvOrig
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivOrig.min ivOrig.max)
            (fun id hBk => (backing_of_cropDim srcOpt dim ivOrig.min ivOrig.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropDim hLR.2.2.1 dim ivOrig.min ivOrig.max)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .cropDim hLOrig (by rw [hFn]; exact hIvOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | sliceBuffer hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVals
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOrig stOrig atCoords with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVals
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atOrig)
            (fun id hBk => (backing_of_sliceBuffer srcOpt atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceBuffer hLR.2.2.1 atOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .sliceBuffer hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceDim] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | sliceDim hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVal
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig atCoord with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVal
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atOrig)
            (fun id hBk => (backing_of_sliceDim srcOpt dim atOrig).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceDim hLR.2.2.1 dim atOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .sliceDim hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .transpose sym src perm body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | transpose hLOpt hBodyOpt =>
      rename_i srcOpt
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_transpose hLR.1 perm)
          (fun _ h => h) (bufCoordMapInRange_transpose srcOpt perm)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_sound_to_spec hRef hP hCalls hTryB hInv1 hBodyOpt
        exact ⟨φ', stOrig', .transpose hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .letStmt lets body isCl isCo maxS, s', aliasesA, shadowed, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_let] at hCalls
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hNotBad
    simp only [Bool.or_eq_true, not_or] at hNotBad
    have hIsCl : isCl = false := Bool.eq_false_iff.mpr hNotBad.1.1
    have hNoSymA : lets.any (fun p => p.1 == symA) = false := Bool.eq_false_iff.mpr hNotBad.1.2
    have hNoMA : exprLetsMentionsAny aliasesA lets = false := Bool.eq_false_iff.mpr hNotBad.2
    subst isCl
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | let_stmt hLetsOpt hBodyOpt =>
      rename_i envOpt₁ st1Opt
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOpt
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hLetsOpt] at hLR
      cases hLetsOrig : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig stOrig lets with
      | error _ => rw [hLetsOrig] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨envOrig₁, st1Orig⟩
        rw [hLetsOrig] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hE1 := envRel_applyLetEnv false hP.1 (by rfl) hInv.env_rel hLetsOpt hLetsOrig
        simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hE1
        have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
            envAOpt envAOrig (aliasesA.filter (fun v => !varIn (lets.map Prod.fst) v)) (lets.map Prod.fst ++ shadowed)
            φ stOpt stOrig envOpt₁ envOrig₁ := {
          st_rel := hInv.st_rel, env_rel := hE1, n0_le_idA := hInv.n0_le_idA, phi_idA := hInv.phi_idA
          symA_in_shadowed := List.mem_append_right _ hInv.symA_in_shadowed
          bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
          esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok, allocA_live := hInv.allocA_live
          esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
          esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
          env_symA := by
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt symA hNoSymA hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig symA hNoSymA hLetsOrig]
            exact hInv.env_symA
          unshadowed_eq := fun v hv => by
            have hNotL : lets.any (fun p => p.1 == v) = false := by
              rw [List.any_eq_false]; intro p hp hEq
              have hEq' : p.1 = v := beq_iff_eq.mp hEq
              exact hv (List.mem_append_left _ (List.mem_map.mpr ⟨p, hp, hEq'⟩))
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt v hNotL hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig v hNotL hLetsOrig]
            exact hInv.unshadowed_eq v (fun hm => hv (List.mem_append_right _ hm))
          idA_tracked := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idA rvu := by
              intro u rvu hu hm hId
              have hInA := hInv.idA_tracked u rvu hu hId
              unfold exprLetsMentionsAny at hNoMA
              have : aliasesA.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
              rw [this] at hNoMA; cases hNoMA
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idA lets envOpt stOpt envOpt₁ stOpt hP.1 hNo hLetsOpt v rv hv with hN | ⟨hNotL, hOld⟩
            · exact absurd hHas hN
            · refine List.mem_filter.mpr ⟨hInv.idA_tracked v rv hOld hHas, ?_⟩
              simp only [Bool.not_eq_true']
              rw [varIn_eq_false]; intro hm
              obtain ⟨p, hp, hpv⟩ := List.mem_map.mp hm
              rw [List.any_eq_false] at hNotL
              exact hNotL p hp (beq_iff_eq.mpr hpv)
        }
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_sound_to_spec hRef hP.2 hCalls hTryB hInv1 hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .let_stmt (by rw [hFn]; exact hLetsOrig) (by simpa [applyLetEnv] using hBodyOrig),
          hSt', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .block _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .check _, _, _, _, _, _, _, _, _, _, _, _, hTry, _, _ => by simp [tryAliasTarget] at hTry

theorem tryAliasTarget_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig : Env} :
    ∀ {s s' : Stmt} {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
        envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (stOpt' : RuntimeState),
        EvalStmtValid opEnv spec rtEnv envOpt stOpt s' (.ok stOpt') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExtExcept idA stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .allocate symB storageB esB dimsB bodyB, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; dsimp only at hTry
    split at hTry
    · rename_i s0 hDir
      simp only [Option.some.injEq] at hTry; subst s'
      split at hDir
      · rename_i hNotIn
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hNotIn
        have hSymBNotA := varIn_eq_false.mp hNotIn.1
        cases hComp : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
        | none => rw [hComp] at hDir; cases hDir
        | some kind =>
          rw [hComp] at hDir
          obtain ⟨hStEq, hEsEq, hPEsA, hPDA, hPDB, hShEs, hShDA, hShDB, hKind⟩ := checkInPlaceCompat_inv hComp
          subst storageB; subst esB
          generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
          cases hEv with
          | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
            rename_i st1Orig st2Orig esVB rawDimsB idB bufBOrig hNewOrig outBody
            cases outBody with
            | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
            | ok stBodyOrig =>
              simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
              subst stOrig'
              have hAgUnsh : ∀ v, v ∉ shadowed → envOpt v = envAOpt v ∧ envOrig v = envAOrig v := hInv.unshadowed_eq
              have hEsOrigA : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esA = .ok (esValA, stOrig) := by
                rw [evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig (env₂ := envAOrig) (fun v hv => by
                  have hN : v ∉ shadowed := fun hm => by
                    unfold exprMentionsAnyVar at hShEs
                    have : shadowed.any (fun w => exprMentionsVar w esA) = true := List.any_eq_true.mpr ⟨v, hm, hv⟩
                    rw [this] at hShEs; cases hShEs
                  exact (hAgUnsh v hN).2)]
                exact hInv.esA_eval_orig stOrig
              have hEsEqP := hEsOrig.symm.trans hEsOrigA
              simp only [Except.ok.injEq, Prod.mk.injEq] at hEsEqP
              rcases hEsEqP with ⟨hEsVEq, hSt1Eq⟩; subst esVB; subst st1Orig
              have hDAOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt) := by
                rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOpt 1 DimVal.unfolded (env₂ := envAOpt) (fun v hv => by
                  have hN : v ∉ shadowed := fun hm => by
                    rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
                    have : dimsA.any (dimExprMentionsAny shadowed) = true :=
                      List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
                    rw [this] at hShDA; cases hShDA
                  exact (hAgUnsh v hN).1)]
                exact hInv.dimsA_eval_opt stOpt
              have hDAOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOrig) := by
                rw [evalDimExprs_env_congr_mentions rtEnv.exprFns (fun _ => true) stOrig 1 DimVal.unfolded (env₂ := envAOrig) (fun v hv => by
                  have hN : v ∉ shadowed := fun hm => by
                    rw [List.any_eq_true] at hv; rcases hv with ⟨de, hde, hdv⟩
                    have : dimsA.any (dimExprMentionsAny shadowed) = true :=
                      List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨v, hm, hdv⟩⟩
                    rw [this] at hShDA; cases hShDA
                  exact (hAgUnsh v hN).2)]
                exact hInv.dimsA_eval_orig stOrig
              have hLAOpt : envOpt.lookupBuf symA = some bufAOpt := by
                simp [Env.lookupBuf, hInv.env_symA.1, RuntimeVal.asBuf?]
              cases kind with
              | clone =>
                dsimp only at hDir
                split at hDir
                · rename_i hChkB
                  simp only [Option.some.injEq] at hDir; subst s0
                  rcases hKind with ⟨hStrNone, hDimsBEquiv⟩
                  have hDEqP := ((evalDimExprs_of_dimExprListEquiv hPDB hPDA hDimsBEquiv).mp hDimsOrig).symm.trans hDAOrig
                  simp only [Except.ok.injEq, Prod.mk.injEq] at hDEqP
                  rcases hDEqP with ⟨hDEq, hSt2Eq⟩; subst rawDimsB; subst st2Orig
                  have hStrOne := evalDimExprs_stride_one_of_isNone hPDA hStrNone hDAOpt
                  have hDropEq : dropTrailingBroadcasts rawDimsA = rawDimsA :=
                    dropTrailingBroadcasts_of_all_nonzero (fun d hd => by rw [hStrOne d hd]; omega)
                  have hBkOpt : bufAOpt.backing = .alloc idA := by rw [hInv.bufA_opt_val]
                  have hMeta : bufAOpt.elemSize = bufBOrig.elemSize ∧
                      bufAOpt.dims = bufBOrig.dims ∧ bufAOpt.coordMap = bufBOrig.coordMap := by
                    have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsA)
                        (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length) := by
                      unfold Heap.alloc at hAllocOrig
                      have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
                      have h1 := (Prod.mk.inj hAllocOrig).1
                      rw [← h2, ← h1]
                    rw [hInv.bufA_opt_val, hB2]; exact ⟨rfl, rfl, rfl⟩
                  have hRange : BufCoordMapInRange bufAOpt := hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1
                  have hNb : ∀ d ∈ bufAOpt.dims, d.stride ≠ 0 := by
                    rw [hInv.bufA_opt_val, hDropEq]; intro d hd; rw [hStrOne d hd]; omega
                  obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig
                    hBkOpt hMeta hRange hNb (Or.inl rfl)
                  obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
                    checkBodyBForInPlace_complete hRef hP.2 hChkB hP1 hBodyOrig
                  obtain ⟨hStDrop, hExtDrop⟩ := stateRel_drop_idA_free_idB hStBody hMask' hExtBody
                    hInv.st_rel.1.n0_le_orig hIdBEq (heapMetaPreserved_length_le hMOrigAlloc)
                  have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idB) :=
                    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hM2Body) (by rw [hIdBEq])
                  exact ⟨fun id => if id == idA then none else φ' id, stBodyOpt,
                    .cloneBuffer hLAOpt hBodyOpt, hStDrop, hExtDrop, hM1Body, hM2All⟩
                · cases hDir
              | crop bounds =>
                dsimp only at hDir
                split at hDir
                · rename_i hChkB
                  simp only [Option.some.injEq] at hDir; subst s0
                  rcases hKind with ⟨hBndEq, hLenEq, hDimCompat⟩; subst bounds
                  have hDBR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
                    (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDB hInv.env_rel.val_rel
                  rw [hDimsOrig] at hDBR
                  cases hDBOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dimsB 1 DimVal.unfolded with
                  | error _ => rw [hDBOpt] at hDBR; cases hDBR
                  | ok pDB =>
                    rcases pDB with ⟨rawDimsBOpt, stDBOpt⟩
                    rw [hDBOpt] at hDBR; rcases hDBR with ⟨hDBEq, hSDB1, hSDB2⟩
                    subst stDBOpt; subst st2Orig; subst rawDimsBOpt
                    have hShB : ∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
                        dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true := by
                      intro dB hdB
                      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdB
                      have hiA : i < dimsA.length := hLenEq.symm ▸ hi
                      have hC := hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                      unfold checkDimCropCompat at hC
                      simp only [Bool.and_eq_true] at hC
                      rcases hC with ⟨⟨⟨⟨_, _⟩, hStrB⟩, hFlB⟩, hM⟩
                      refine ⟨hStrB, hFlB, ?_, ?_⟩
                      · cases h1 : dimsA[i].bounds.min <;> cases h2 : dimsA[i].bounds.max <;>
                        cases h3 : dimsB[i].bounds.min <;> cases h4 : dimsB[i].bounds.max <;>
                        simp [h1, h2, h3, h4] at hM ⊢
                      · cases h1 : dimsA[i].bounds.min <;> cases h2 : dimsA[i].bounds.max <;>
                        cases h3 : dimsB[i].bounds.min <;> cases h4 : dimsB[i].bounds.max <;>
                        simp [h1, h2, h3, h4] at hM ⊢
                    obtain ⟨hEvBndOpt, _⟩ :=
                      evalOptIntervalList_of_evalDimExprs_crop rtEnv.exprFns (fun _ => true) envOpt stOpt
                        hShB hDBOpt (List.all_eq_true.mp hPDB)
                    obtain ⟨hLenA, hGetA⟩ := evalDimExprs_getElem? rtEnv.exprFns (fun _ => true) envOpt stOpt
                      (List.all_eq_true.mp hPDA) hDAOpt
                    obtain ⟨hLenB, hGetB⟩ := evalDimExprs_getElem? rtEnv.exprFns (fun _ => true) envOpt stOpt
                      (List.all_eq_true.mp hPDB) hDBOpt
                    have hSubIdx : ∀ (i : Nat) (dA dB : DimVal), rawDimsA[i]? = some dA → rawDimsB[i]? = some dB →
                        dA.stride = 1 ∧ dA.foldFactor = DimVal.unfolded ∧
                        dB.stride = 1 ∧ dB.foldFactor = DimVal.unfolded ∧
                        dA.min ≤ dB.min ∧ dB.min ≤ dB.max ∧ dB.max ≤ dA.max := by
                      intro i dA dB hdA hdB
                      have hiA : i < dimsA.length := hLenA ▸ (List.getElem?_eq_some_iff.mp hdA).1
                      have hiB : i < dimsB.length := hLenEq ▸ hiA
                      exact checkDimCropCompat_eval
                        ((List.all_eq_true.mp hPDA) dimsA[i] (List.getElem_mem hiA))
                        ((List.all_eq_true.mp hPDB) dimsB[i] (List.getElem_mem hiB))
                        (hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hiB))
                        (hGetA i dimsA[i] dA (List.getElem?_eq_getElem hiA) hdA)
                        (hGetB i dimsB[i] dB (List.getElem?_eq_getElem hiB) hdB)
                    have hDropA : dropTrailingBroadcasts rawDimsA = rawDimsA :=
                      dropTrailingBroadcasts_of_all_nonzero (fun d hd => by
                        obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                        have hiB : i < rawDimsB.length := by omega
                        have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)
                        omega)
                    have hDropB : dropTrailingBroadcasts rawDimsB = rawDimsB :=
                      dropTrailingBroadcasts_of_all_nonzero (fun d hd => by
                        obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                        have hiA : i < rawDimsA.length := by omega
                        have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                        omega)
                    set evBnds := rawDimsB.map (fun d => (some d.min, some d.max))
                    have hCropEq : bufAOpt.cropBuffer evBnds = { bufAOpt with dims := rawDimsB } := by
                      apply cropBuffer_of_subbox (by rw [hInv.bufA_opt_val, hDropA]; dsimp only; omega)
                      intro i dA dB hdA hdB
                      rw [hInv.bufA_opt_val, hDropA] at hdA
                      have hS := hSubIdx i dA dB hdA hdB
                      exact ⟨by omega, by omega, hS.2.2.2.2.1, hS.2.2.2.2.2.1, hS.2.2.2.2.2.2⟩
                    have hBkOpt : (bufAOpt.cropBuffer evBnds).backing = .alloc idA := by
                      rw [hCropEq, hInv.bufA_opt_val]
                    have hMeta : (bufAOpt.cropBuffer evBnds).elemSize = bufBOrig.elemSize ∧
                        (bufAOpt.cropBuffer evBnds).dims = bufBOrig.dims ∧
                        (bufAOpt.cropBuffer evBnds).coordMap = bufBOrig.coordMap := by
                      have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsB)
                          (CoordMap.identity (dropTrailingBroadcasts rawDimsB).length) := by
                        unfold Heap.alloc at hAllocOrig
                        have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
                        have h1 := (Prod.mk.inj hAllocOrig).1
                        rw [← h2, ← h1]
                      rw [hCropEq, hInv.bufA_opt_val, hDropA, hB2, hDropB]
                      exact ⟨rfl, rfl, by rw [show rawDimsA.length = rawDimsB.length by omega]⟩
                    have hRange : BufCoordMapInRange (bufAOpt.cropBuffer evBnds) :=
                      bufCoordMapInRange_cropBuffer (hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1) evBnds
                    have hNb : ∀ d ∈ (bufAOpt.cropBuffer evBnds).dims, d.stride ≠ 0 := by
                      rw [hCropEq]; dsimp only; intro d hd
                      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                      have hiA : i < rawDimsA.length := by omega
                      have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                      omega
                    have hCompatDims : (dropTrailingBroadcasts rawDimsA).length = (dropTrailingBroadcasts rawDimsB).length ∧
                        (∀ d ∈ dropTrailingBroadcasts rawDimsA, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
                        (∀ d ∈ dropTrailingBroadcasts rawDimsB, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) := by
                      rw [hDropA, hDropB]
                      refine ⟨by omega, fun d hd => ?_, fun d hd => ?_⟩
                      · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                        have hiB : i < rawDimsB.length := by omega
                        have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)
                        exact ⟨by omega, by rw [hS.2.1, DimVal.unfolded]; omega⟩
                      · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
                        have hiA : i < rawDimsA.length := by omega
                        have hS := hSubIdx i rawDimsA[i] rawDimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
                        exact ⟨by omega, by rw [hS.2.2.2.1, DimVal.unfolded]; omega⟩
                    obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig
                      hBkOpt hMeta hRange hNb (Or.inr hCompatDims)
                    obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
                      checkBodyBForInPlace_complete hRef hP.2 hChkB hP1 hBodyOrig
                    obtain ⟨hStDrop, hExtDrop⟩ := stateRel_drop_idA_free_idB hStBody hMask' hExtBody
                      hInv.st_rel.1.n0_le_orig hIdBEq (heapMetaPreserved_length_le hMOrigAlloc)
                    have hM2All : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idB) :=
                      heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hM2Body) (by rw [hIdBEq])
                    exact ⟨fun id => if id == idA then none else φ' id, stBodyOpt,
                      .cropBuffer hLAOpt hEvBndOpt hBodyOpt, hStDrop, hExtDrop, hM1Body, hM2All⟩
                · cases hDir
      · cases hDir
    · -- Recursive fallthrough through an intervening `allocate symB` wrapper
      split at hTry; · cases hTry
      rename_i hSymBNeA
      have hSymBNeA' : symB ≠ symA := fun hEq => hSymBNeA (by simp [hEq])
      rw [Option.map_eq_some_iff] at hTry
      rcases hTry with ⟨bodyB', hTryB, rfl⟩
      generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
      cases hEv with
      | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
        rename_i st1Orig st2Orig esV rawDims idXOrig bXOrig hXOrig outBody
        cases outBody with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
        | ok stBodyOrig =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
          subst stOrig'
          have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_rel.val_rel
          rw [hEsOrig] at hEsR
          cases hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esB with
          | error _ => rw [hEsOpt] at hEsR; cases hEsR
          | ok pEs =>
            rcases pEs with ⟨esOpt, st1Opt⟩
            rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
            have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
              (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel
            rw [hDimsOrig] at hDR
            cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dimsB 1 DimVal.unfolded with
            | error _ => rw [hDOpt] at hDR; cases hDR
            | ok pD =>
              rcases pD with ⟨dimsOpt, st2Opt⟩
              rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst dimsOpt
              set rOpt := stOpt.heap.alloc (dropTrailingBroadcasts rawDims) esV storageB
              have hAS := heapRel_alloc_sync hInv.st_rel.1 (dropTrailingBroadcasts rawDims) esV storageB
              rw [hAllocOrig] at hAS
              rcases hAS with ⟨hHAlloc, hExtAlloc, hM1Alloc, hM2Alloc, hBufRel, _⟩
              have hIdXEq : rOpt.1 = ⟨stOpt.heap.allocs.length⟩ := rfl
              have hIdXOrigEq : idXOrig = ⟨stOrig.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
              have hIdXVal : rOpt.1.id = stOpt.heap.allocs.length := rfl
              have hIdXOrigVal : idXOrig.id = stOrig.heap.allocs.length := by rw [hIdXOrigEq]
              have hIdALt : idA.id < stOpt.heap.allocs.length := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
              have hNeA : rOpt.1 ≠ idA := by intro h; rw [h] at hIdXVal; omega
              have hBkX : rOpt.2.1.backing = .alloc rOpt.1 := rfl
              have hRangeX : BufCoordMapInRange rOpt.2.1 :=
                bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts rawDims) esV storageB
              have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
                  envAOpt envAOrig (aliasesA.filter (· != symB)) (symB :: shadowed)
                  (fun id => if id == rOpt.1 then some idXOrig else φ id)
                  { stOpt with heap := rOpt.2.2 } { stOrig with heap := hXOrig }
                  (envOpt.set symB (.buf rOpt.2.1)) (envOrig.set symB (.buf bXOrig)) := {
                st_rel := ⟨hHAlloc, hInv.st_rel.2.1, hInv.st_rel.2.2.1, hInv.st_rel.2.2.2⟩
                env_rel := by
                  have hStep := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh hExtAlloc hM1Alloc hInv.env_rel
                  have hSet := envRel_set_buf_unmasked hStep symB hBufRel (fun _ _ _ => trivial) hRangeX
                    (fun id _ hBk hLt _ => by rw [hBkX, BufBacking.alloc.injEq] at hBk; subst id; rw [hIdXVal] at hLt; have := hInv.st_rel.1.n0_le_opt; omega)
                  simpa using hSet
                n0_le_idA := hInv.n0_le_idA
                phi_idA := by simp [beq_false_of_ne (Ne.symm hNeA), hInv.phi_idA]
                symA_in_shadowed := List.mem_cons_of_mem _ hInv.symA_in_shadowed
                bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
                esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok
                allocA_live := by
                  obtain ⟨aA, hGA, hAlA, hDA, hEA, hSA⟩ := hInv.allocA_live
                  obtain ⟨aA', hGA', hDA', hEA', hSA', hAlA'⟩ := hM1Alloc idA aA hGA
                  exact ⟨aA', hGA', hAlA'.trans hAlA, hDA'.trans hDA, hEA'.trans hEA, hSA'.trans hSA⟩
                esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
                esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
                env_symA := by rw [Env.set_ne _ _ (Ne.symm hSymBNeA'), Env.set_ne _ _ (Ne.symm hSymBNeA')]; exact hInv.env_symA
                unshadowed_eq := fun v hv => by
                  have hNe : v ≠ symB := fun h => hv (h ▸ List.mem_cons_self)
                  rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
                  exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm))
                idA_tracked := fun v rv hv hHas => by
                  by_cases hvs : v = symB
                  · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
                    simp only [ValHasAllocId, hBkX, BufBacking.alloc.injEq] at hHas
                    exact absurd hHas hNeA
                  · rw [Env.set_ne _ _ hvs] at hv
                    exact List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩
              }
              obtain ⟨φ', stBodyOpt, hBodyOpt, hStBody, hExtBody, hM1Body, hM2Body⟩ :=
                tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
              have hφX : φ' rOpt.1 = some idXOrig := hExtBody.2.1 rOpt.1 idXOrig hNeA (by simp)
              have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφX (by rw [hIdXVal]; exact hInv.st_rel.1.n0_le_opt)
              have hM1All := heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (Nat.le_refl _)
              have hM2All := heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (by rw [hIdXOrigVal])
              have hExtAll : PhiExtExcept idA stOpt.heap stOrig.heap φ φ' := by
                refine ⟨hExtBody.1, fun id1 id2 hNe hφ => ?_, fun id1 id2 hφ => ?_⟩
                · have hLt := (hInv.st_rel.1.dom_lt id1 id2 hφ).1
                  have hNeX : id1 ≠ rOpt.1 := fun h => by rw [h, hIdXVal] at hLt; omega
                  exact hExtBody.2.1 id1 id2 hNe (by simp [beq_false_of_ne hNeX, hφ])
                · rcases hExtBody.2.2 id1 id2 hφ with ⟨hNe, h1⟩ | ⟨hGe1, hGe2⟩
                  · by_cases hX : id1 = rOpt.1
                    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2
                      exact Or.inr ⟨Nat.le_refl _, by rw [hIdXOrigVal]⟩
                    · simp only [beq_false_of_ne hX, Bool.false_eq_true, ↓reduceIte] at h1
                      exact Or.inl ⟨hNe, h1⟩
                  · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1,
                      Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩
              refine ⟨φ', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive rOpt.1 }, ?_,
                ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩, hExtAll, hM1All, hM2All⟩
              exact EvalStmtValid.allocate_ok hEsOpt hDOpt hEsGe hDimsOk
                (rfl : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) esV storageB = (rOpt.1, rOpt.2.1, rOpt.2.2))
                hBodyOpt
  | .makeBuffer sym baseE? esE? dims body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hNotBad
    simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hNotBad
    have hSymNeA : sym ≠ symA := hNotBad.1
    have hBaseNA : optExprMentionsAny aliasesA baseE? = false := Bool.eq_false_iff.mpr hNotBad.2
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
      rename_i st1Orig st2Orig st3Orig esV baseOrig? rawDims bufOrig
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_rel.val_rel
      rw [hEsOrig] at hEsR
      cases hEsOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esE? 0 with
      | error _ => rw [hEsOpt] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOpt, st1Opt⟩
        rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
        obtain ⟨baseOpt?, hSt2Eq, hBaseOpt, hBaseRel, hBaseProps⟩ :=
          basePair_complete (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_rel baseE? baseOrig?
            hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOrig)
        subst st2Orig
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel
        rw [hDimsOrig] at hDR
        cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dims 1 DimVal.unfolded with
        | error _ => rw [hDOpt] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOpt, st3Opt⟩
          rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst dimsOpt
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOrig] at hMR
          cases hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims with
          | error _ => rw [hBuildOpt] at hMR; cases hMR
          | ok bufOpt =>
            rw [hBuildOpt] at hMR
            have hValOpt : bufOpt.validate = true := by
              unfold BufferVal.validate at hValOrig ⊢; rw [hMR.1, hMR.2.1]; exact hValOrig
            have hNoIdA : ¬ ValHasAllocId idA (.buf bufOpt) := by
              intro hHas
              rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
              · simp only [ValHasAllocId, hN] at hHas; cases hHas
              · cases baseE? with
                | none => rw [hBaseOpt.1] at hp; cases hp
                | some be =>
                  rcases hBaseOpt with ⟨bv, hbv, hEq⟩
                  rw [hEq, Option.some.injEq] at hp; subst bv
                  have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVar u be = true → ¬ ValHasAllocId idA rvu := by
                    intro u rvu hu hm hId
                    have hInA := hInv.idA_tracked u rvu hu hId
                    simp only [optExprMentionsAny, exprMentionsAnyVar] at hBaseNA
                    have : aliasesA.any (fun w => exprMentionsVar w be) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
                    rw [this] at hBaseNA; cases hBaseNA
                  exact evalExpr_noAllocId rtEnv.exprFns (fun _ => true) idA be envOpt stOpt stOpt
                    (.ptr (some p)) hP.1.1.1 hNo hbv (hEqB.symm.trans hHas)
            have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
                envAOpt envAOrig (aliasesA.filter (· != sym)) (sym :: shadowed) φ stOpt stOrig
                (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := {
              st_rel := hInv.st_rel
              env_rel := by
                have hSet := envRel_set_buf_unmasked hInv.env_rel sym hMR (fun _ _ _ => trivial)
                  (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                    rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                    · rw [hN] at hBk; cases hBk
                    · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
                simpa using hSet
              n0_le_idA := hInv.n0_le_idA, phi_idA := hInv.phi_idA
              symA_in_shadowed := List.mem_cons_of_mem _ hInv.symA_in_shadowed
              bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
              esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok, allocA_live := hInv.allocA_live
              esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
              esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
              env_symA := by rw [Env.set_ne _ _ (Ne.symm hSymNeA), Env.set_ne _ _ (Ne.symm hSymNeA)]; exact hInv.env_symA
              unshadowed_eq := fun v hv => by
                have hNe : v ≠ sym := fun h => hv (h ▸ List.mem_cons_self)
                rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]
                exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm))
              idA_tracked := fun v rv hv hHas => by
                by_cases hvs : v = sym
                · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA
                · rw [Env.set_ne _ _ hvs] at hv
                  exact List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩
            }
            obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
              tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
            refine ⟨φ', stOpt', .makeBuffer_ok hEsOpt ?_ hDOpt hBuildOpt hValOpt hBodyOpt,
              hSt', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOpt
            | some _ => exact hBaseOpt
  | .cloneBuffer sym src body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cloneBuffer hLOrig hBodyOrig =>
      rename_i srcOrig
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) hLR.2.2.1
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_complete hRef hP hTryB hInv1 hBodyOrig
        exact ⟨φ', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cropBuffer hLOrig hBndOrig hBodyOrig =>
      rename_i st1Orig srcOrig evBnds
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel
      rw [hBndOrig] at hBR
      cases hBndOpt : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOpt stOpt bounds with
      | error _ => rw [hBndOpt] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOpt, st1Opt⟩
        rw [hBndOpt] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBndsOpt
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBnds)
            (fun id hBk => (backing_of_cropBuffer srcOpt evBnds).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropBuffer hLR.2.2.1 evBnds)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
          exact ⟨φ', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | cropDim hLOrig hIvOrig hBodyOrig =>
      rename_i st1Orig srcOrig ivV
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hInv.env_rel.val_rel
        rw [hIvOrig] at hIvR
        cases hIvOpt : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOpt stOpt bounds
            (srcOrig.dim dim).bounds with
        | error _ => rw [hIvOpt] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOpt, st1Opt⟩
          rw [hIvOpt] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivOpt
          rw [← hDimEq] at hIvOpt
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivV.min ivV.max)
            (fun id hBk => (backing_of_cropDim srcOpt dim ivV.min ivV.max).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_cropDim hLR.2.2.1 dim ivV.min ivV.max)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
          exact ⟨φ', stOpt', .cropDim hLOpt hIvOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | sliceBuffer hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVals
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOpt stOpt atCoords with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atVals)
            (fun id hBk => (backing_of_sliceBuffer srcOpt atVals).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceBuffer hLR.2.2.1 atVals)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
          exact ⟨φ', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | sliceDim hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVal
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt atCoord with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atVal)
            (fun id hBk => (backing_of_sliceDim srcOpt dim atVal).elim (fun h => h ▸ hBk) (fun h => by rw [h] at hBk; cases hBk))
            (bufCoordMapInRange_sliceDim hLR.2.2.1 dim atVal)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
          exact ⟨φ', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .transpose sym src perm body, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hSymNeA; have hSymNeA' : sym ≠ symA := fun h => hSymNeA (by simp [h])
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | transpose hLOrig hBodyOrig =>
      rename_i srcOrig
      have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hInv1 := tryAliasInv_set_view hInv hSymNeA' hLOpt hLOrig (bufRel_transpose hLR.1 perm)
          (fun _ h => h) (bufCoordMapInRange_transpose srcOpt perm)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_complete hRef hP hTryB hInv1 hBodyOrig
        exact ⟨φ', stOpt', .transpose hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .letStmt lets body isCl isCo maxS, s', aliasesA, shadowed, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hTry, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    unfold tryAliasTarget at hTry; split at hTry; · cases hTry
    rename_i hNotBad
    simp only [Bool.or_eq_true, not_or] at hNotBad
    have hIsCl : isCl = false := Bool.eq_false_iff.mpr hNotBad.1.1
    have hNoSymA : lets.any (fun p => p.1 == symA) = false := Bool.eq_false_iff.mpr hNotBad.1.2
    have hNoMA : exprLetsMentionsAny aliasesA lets = false := Bool.eq_false_iff.mpr hNotBad.2
    subst isCl
    rw [Option.map_eq_some_iff] at hTry; rcases hTry with ⟨body', hTryB, rfl⟩
    cases hEv with
    | let_stmt hLetsOrig hBodyOrig =>
      rename_i envOrig₁ st1Orig
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOrig
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hLetsOrig] at hLR
      cases hLetsOpt : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt stOpt lets with
      | error _ => rw [hLetsOpt] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨envOpt₁, st1Opt⟩
        rw [hLetsOpt] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hE1 := envRel_applyLetEnv false hP.1 (by rfl) hInv.env_rel hLetsOpt hLetsOrig
        simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hE1
        have hInv1 : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
            envAOpt envAOrig (aliasesA.filter (fun v => !varIn (lets.map Prod.fst) v)) (lets.map Prod.fst ++ shadowed)
            φ stOpt stOrig envOpt₁ envOrig₁ := {
          st_rel := hInv.st_rel, env_rel := hE1, n0_le_idA := hInv.n0_le_idA, phi_idA := hInv.phi_idA
          symA_in_shadowed := List.mem_append_right _ hInv.symA_in_shadowed
          bufA_opt_val := hInv.bufA_opt_val, bufA_orig_val := hInv.bufA_orig_val
          esA_ge := hInv.esA_ge, dimsA_ok := hInv.dimsA_ok, allocA_live := hInv.allocA_live
          esA_eval_opt := hInv.esA_eval_opt, dimsA_eval_opt := hInv.dimsA_eval_opt
          esA_eval_orig := hInv.esA_eval_orig, dimsA_eval_orig := hInv.dimsA_eval_orig
          env_symA := by
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt symA hNoSymA hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig symA hNoSymA hLetsOrig]
            exact hInv.env_symA
          unshadowed_eq := fun v hv => by
            have hNotL : lets.any (fun p => p.1 == v) = false := by
              rw [List.any_eq_false]; intro p hp hEq
              have hEq' : p.1 = v := beq_iff_eq.mp hEq
              exact hv (List.mem_append_left _ (List.mem_map.mpr ⟨p, hp, hEq'⟩))
            rw [evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOpt envOpt₁ stOpt stOpt v hNotL hLetsOpt,
                evalLetExprBindings_preserves_unmentioned rtEnv.exprFns (fun _ => true) lets envOrig envOrig₁ stOrig stOrig v hNotL hLetsOrig]
            exact hInv.unshadowed_eq v (fun hm => hv (List.mem_append_right _ hm))
          idA_tracked := fun v rv hv hHas => by
            have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idA rvu := by
              intro u rvu hu hm hId
              have hInA := hInv.idA_tracked u rvu hu hId
              unfold exprLetsMentionsAny at hNoMA
              have : aliasesA.any (fun w => exprMentionsVarLets w lets) = true := List.any_eq_true.mpr ⟨u, hInA, hm⟩
              rw [this] at hNoMA; cases hNoMA
            rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) idA lets envOpt stOpt envOpt₁ stOpt hP.1 hNo hLetsOpt v rv hv with hN | ⟨hNotL, hOld⟩
            · exact absurd hHas hN
            · refine List.mem_filter.mpr ⟨hInv.idA_tracked v rv hOld hHas, ?_⟩
              simp only [Bool.not_eq_true']
              rw [varIn_eq_false]; intro hm
              obtain ⟨p, hp, hpv⟩ := List.mem_map.mp hm
              rw [List.any_eq_false] at hNotL
              exact hNotL p hp (beq_iff_eq.mpr hpv)
        }
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          tryAliasTarget_complete hRef hP.2 hTryB hInv1 hBodyOrig
        exact ⟨φ', stOpt', .let_stmt hLetsOpt (by simpa [applyLetEnv] using hBodyOpt),
          hSt', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .block _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, _, hTry, _, _
  | .check _, _, _, _, _, _, _, _, _, _, _, hTry, _, _ => by simp [tryAliasTarget] at hTry

/-! ### Section 5: Top-Level `aliasInPlaceStep`, `aliasInPlaceLoop`, and `aliasInPlace` Soundness & Completeness -/

mutual

theorem stmtNoMaskEscape_nil : ∀ {s : Stmt}, stmtIsPureSeq s = true → stmtNoMaskEscape [] s = true
  | .nop, _ => rfl
  | .callStmt _ _ _ _ _, _ => rfl
  | .copyStmt _ _ _ _ _ _, _ => rfl
  | .check _, _ => rfl
  | .letStmt lets body isCl isCo maxS, hP => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_let]
    have hF : (if isCl = true then ([] : List Var) else [].filter (fun v => !lets.any (fun p => p.1 == v))) = [] := by
      cases isCl <;> rfl
    rw [hF]; simp [exprLetsMentionsAny, stmtNoMaskEscape_nil hP.2]
  | .block stmts, hP => by
    rw [stmtIsPureSeq_block] at hP
    rw [stmtNoMaskEscape_block]; exact stmtListNoMaskEscape_nil hP
  | .loop sym mw bounds step? body, hP => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_loop]; simpa using stmtNoMaskEscape_nil hP.2
  | .allocate sym st es dims body, hP => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_allocate]; simpa using stmtNoMaskEscape_nil hP.2
  | .makeBuffer sym base? es? dims body, hP => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_makeBuffer]
    have hB : optExprMentionsAny [] base? = false := by cases base? <;> rfl
    simp [hB, stmtNoMaskEscape_nil hP.2]
  | .cloneBuffer sym src body, hP => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    rw [stmtNoMaskEscape_cloneBuffer]; simp [varIn, stmtNoMaskEscape_nil hP]
  | .cropBuffer sym src bounds body, hP => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropBuffer]; simp [varIn, stmtNoMaskEscape_nil hP.2]
  | .cropDim sym src dim bounds body, hP => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_cropDim]; simp [varIn, stmtNoMaskEscape_nil hP.2]
  | .sliceBuffer sym src atCoords body, hP => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceBuffer]; simp [varIn, stmtNoMaskEscape_nil hP.2]
  | .sliceDim sym src dim atCoord body, hP => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [stmtNoMaskEscape_sliceDim]; simp [varIn, stmtNoMaskEscape_nil hP.2]
  | .transpose sym src perm body, hP => by
    rw [stmtIsPureSeq_transpose] at hP
    rw [stmtNoMaskEscape_transpose]; simp [varIn, stmtNoMaskEscape_nil hP]
  | .async _ _ _, hP => by simp [stmtIsPureSeq] at hP

theorem stmtListNoMaskEscape_nil : ∀ {ss : List Stmt}, stmtListIsPureSeq ss = true → stmtListNoMaskEscape [] ss = true
  | [], _ => rfl
  | s :: rest, hP => by
    simp only [stmtListIsPureSeq, stmtListNoMaskEscape, Bool.and_eq_true] at hP ⊢
    exact ⟨stmtNoMaskEscape_nil hP.1, stmtListNoMaskEscape_nil hP.2⟩

end

/-- Helper: a fresh `idA` with `idA.id = stOpt.heap.allocs.length` cannot appear in any value
    of `envOpt` when `StateRel` and `EnvRel` hold on `stOpt`. -/
theorem envRel_fresh_id_absent {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    {idA : AllocId} (hIdA : idA.id = stOpt.heap.allocs.length) :
    ∀ v rv, envOpt v = some rv → ¬ ValHasAllocId idA rv := by
  intro v rv hv hHas
  have hVR := hE.val_rel v; rw [hv] at hVR
  cases h2 : envOrig v with
  | none => rw [h2] at hVR; exact hVR.elim
  | some rv2 =>
    rw [h2] at hVR
    cases rv with
    | int _ => cases hHas
    | task _ => cases hHas
    | buf b1 =>
      cases rv2 with
      | buf b2 =>
        have hBk := hVR.2.2.2; rw [hHas] at hBk
        cases hbk2 : b2.backing with
        | none => rw [hbk2] at hBk; cases hBk
        | const _ => rw [hbk2] at hBk; cases hBk
        | alloc id2 =>
          rw [hbk2] at hBk
          have hLt := (hSt.1.dom_lt idA id2 hBk).1; omega
      | _ => cases hVR
    | ptr p1 =>
      cases p1 with
      | none => cases hHas
      | some q1 =>
        cases rv2 with
        | ptr p2 =>
          cases p2 with
          | none => cases hVR
          | some q2 =>
            have hBk := hVR.2; rw [hHas] at hBk
            cases hbk2 : q2.backing with
            | none => rw [hbk2] at hBk; cases hBk
            | const _ => rw [hbk2] at hBk; cases hBk
            | alloc id2 =>
              rw [hbk2] at hBk
              have hLt := (hSt.1.dom_lt idA id2 hBk).1; omega
        | _ => cases hVR

/-- Soundness for the direct hit of `aliasInPlaceStep` on `allocate symA storageA esA dimsA body`
    when `tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body'`. -/
theorem step_sound_alloc_direct {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr} {body body' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env}
    (hPEs : isPureExpr esA = true) (hPDims : dimsA.all isPureDimExpr = true)
    (hPBody : stmtIsPureSeq body = true) (hCalls : AllCallsInSpec spec body)
    (hTry : tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body')
    (hSt : StateRel n₀ φ (fun _ _ => True) stOpt stOrig)
    (hE : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.allocate symA storageA esA dimsA body') (.ok stOpt')) :
    ∃ φ' stOrig',
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.allocate symA storageA esA dimsA body) (.ok stOrig') ∧
      StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
  cases hEv with
  | allocate_fail _ _ _ => cases hOutEq
  | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
    rename_i st1Opt st2Opt esValA rawDimsA idA bufAOpt hNewOpt outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOpt =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
      subst stOpt'
      have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPEs hE.val_rel
      rw [hEsOpt] at hEsR
      cases hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esA with
      | error _ => rw [hEsOrig] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOrig, st1Orig⟩
        rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esValA
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
        rw [hDimsOpt] at hDR
        cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dimsA 1 DimVal.unfolded with
        | error _ => rw [hDOrig] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOrig, st2Orig⟩
          rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst rawDimsA
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storageA with ⟨idAOrig, bufAOrig, hNewOrig⟩
          have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts dimsOrig) esOrig storageA
          rw [hAllocOpt, hAllocOrig] at hAS
          rcases hAS with ⟨hHAlloc, hExtAlloc, hMOptAlloc, hMOrigAlloc, hBufRel, _⟩
          have hIdAEq : idA = ⟨stOpt.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
          have hIdAOrigEq : idAOrig = ⟨stOrig.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
          have hBufAOptVal : bufAOpt = BufferVal.mk (.alloc idA) esOrig (dropTrailingBroadcasts dimsOrig)
              (CoordMap.identity (dropTrailingBroadcasts dimsOrig).length) := by
            unfold Heap.alloc at hAllocOpt
            have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1
            have h1 := (Prod.mk.inj hAllocOpt).1
            rw [← h2, ← h1]
          have hBufAOrigVal : bufAOrig = BufferVal.mk (.alloc idAOrig) esOrig (dropTrailingBroadcasts dimsOrig)
              (CoordMap.identity (dropTrailingBroadcasts dimsOrig).length) := by
            unfold Heap.alloc at hAllocOrig
            have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
            have h1 := (Prod.mk.inj hAllocOrig).1
            rw [← h2, ← h1]
          have hNewOptLen : hNewOpt.allocs.length = stOpt.heap.allocs.length + 1 := by
            unfold Heap.alloc at hAllocOpt; rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).2]; simp
          have hNewOrigLen : hNewOrig.allocs.length = stOrig.heap.allocs.length + 1 := by
            unfold Heap.alloc at hAllocOrig; rw [← (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).2]; simp
          have hGetAOpt : hNewOpt.get? idA = some (Alloc.empty (dropTrailingBroadcasts dimsOrig) esOrig storageA) := by
            unfold Heap.alloc at hAllocOpt
            rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).2, hIdAEq]; unfold Heap.get?
            rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]
          have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMOptAlloc hE
          have hBufRange : BufCoordMapInRange bufAOpt := by
            have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts dimsOrig) esOrig storageA
            rw [hAllocOpt] at h; exact h
          have hEBody := envRel_set_buf_unmasked hEAlloc symA hBufRel (fun _ _ _ => trivial) hBufRange
            (fun id _ hBk hLt _ => by
              rw [hBufAOptVal] at hBk; simp only [BufBacking.alloc.injEq] at hBk
              subst id; rw [hIdAEq] at hLt; dsimp only at hLt; have := hSt.1.n0_le_opt; omega)
          have hTryInv : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig
              esOrig dimsOrig envOpt envOrig [symA] [symA]
              (fun id => if id == idA then some idAOrig else φ id)
              { stOpt with heap := hNewOpt } { stOrig with heap := hNewOrig }
              (envOpt.set symA (.buf bufAOpt)) (envOrig.set symA (.buf bufAOrig)) := {
            st_rel := ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
            env_rel := by simpa using hEBody
            n0_le_idA := by rw [hIdAEq]; exact hSt.1.n0_le_opt
            phi_idA := by simp
            symA_in_shadowed := List.mem_cons_self
            bufA_opt_val := hBufAOptVal
            bufA_orig_val := hBufAOrigVal
            esA_ge := hEsGe
            dimsA_ok := hDimsOk
            allocA_live := ⟨Alloc.empty (dropTrailingBroadcasts dimsOrig) esOrig storageA, hGetAOpt, rfl, rfl, rfl, rfl⟩
            esA_eval_opt := fun st => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr
              ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOpt).1, rfl⟩
            dimsA_eval_opt := fun _ => evalDimExprs_state_indep rtEnv.exprFns (fun _ => true) hPDims hDimsOpt
            esA_eval_orig := fun st => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr
              ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOrig).1, rfl⟩
            dimsA_eval_orig := fun _ => evalDimExprs_state_indep rtEnv.exprFns (fun _ => true) hPDims hDOrig
            env_symA := ⟨by simp [Env.set_same], by simp [Env.set_same]⟩
            unshadowed_eq := fun v hv => by
              have hNe : v ≠ symA := fun h => hv (h ▸ List.mem_cons_self)
              exact ⟨Env.set_ne _ _ hNe, Env.set_ne _ _ hNe⟩
            idA_tracked := fun v rv hv hHas => by
              by_cases hvs : v = symA
              · subst v; exact List.mem_cons_self
              · rw [Env.set_ne _ _ hvs] at hv
                exact absurd hHas (envRel_fresh_id_absent hSt hE (by rw [hIdAEq]) v rv hv)
          }
          obtain ⟨φ', stBodyOrig, hBodyOrig, hStBody, hExtExcept, hMOptBody, hMOrigBody⟩ :=
            tryAliasTarget_sound_to_spec hRef hPBody hCalls hTry hTryInv hBodyOpt
          obtain ⟨hStFinal, hExtFinal⟩ := stateRel_outer_alloc_drop hSt hStBody hExtExcept
            (by rw [hIdAEq]) (by rw [hIdAOrigEq]) hNewOptLen hNewOrigLen
          have hMOptAll : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idA) :=
            heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOptAlloc hMOptBody) (by rw [hIdAEq])
          have hMOrigAll : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idAOrig) :=
            heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hMOrigBody) (by rw [hIdAOrigEq])
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          refine ⟨φ', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idAOrig }, ?_,
            hStFinal, hExtFinal, hMOptAll, hMOrigAll⟩
          exact EvalStmt.allocate_ok (rtEnv := rtEnvSpec opEnv)
            (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig)
            hEsGe hDimsOk hAllocOrig hBodyOrig

/-- Completeness for the direct hit of `aliasInPlaceStep` on `allocate symA storageA esA dimsA body`
    when `tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body'`. -/
theorem step_complete_alloc_direct {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr} {body body' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env}
    (hPEs : isPureExpr esA = true) (hPDims : dimsA.all isPureDimExpr = true)
    (hPBody : stmtIsPureSeq body = true)
    (hTry : tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body')
    (hSt : StateRel n₀ φ (fun _ _ => True) stOpt stOrig)
    (hE : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.allocate symA storageA esA dimsA body) (.ok stOrig')) :
    ∃ φ' stOpt',
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.allocate symA storageA esA dimsA body') (.ok stOpt') ∧
      StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
      PhiExt stOpt.heap stOrig.heap φ φ' ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧
      HeapMetaPreserved stOrig.heap stOrig'.heap := by
  generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
  cases hEv with
  | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
    rename_i st1Orig st2Orig esValA rawDimsA idAOrig bufAOrig hNewOrig outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOrig =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
      subst stOrig'
      have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hPEs hE.val_rel
      rw [hEsOrig] at hEsR
      cases hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esA with
      | error _ => rw [hEsOpt] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOpt, st1Opt⟩
        rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDims hE.val_rel
        rw [hDimsOrig] at hDR
        cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded with
        | error _ => rw [hDOpt] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOpt, st2Opt⟩
          rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst dimsOpt
          rcases hAllocOpt : stOpt.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA with ⟨idA, bufAOpt, hNewOpt⟩
          have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts rawDimsA) esValA storageA
          rw [hAllocOpt, hAllocOrig] at hAS
          rcases hAS with ⟨hHAlloc, hExtAlloc, hMOptAlloc, hMOrigAlloc, hBufRel, _⟩
          have hIdAEq : idA = ⟨stOpt.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
          have hIdAOrigEq : idAOrig = ⟨stOrig.heap.allocs.length⟩ := by
            unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
          have hBufAOptVal : bufAOpt = BufferVal.mk (.alloc idA) esValA (dropTrailingBroadcasts rawDimsA)
              (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length) := by
            unfold Heap.alloc at hAllocOpt
            have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1
            have h1 := (Prod.mk.inj hAllocOpt).1
            rw [← h2, ← h1]
          have hBufAOrigVal : bufAOrig = BufferVal.mk (.alloc idAOrig) esValA (dropTrailingBroadcasts rawDimsA)
              (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length) := by
            unfold Heap.alloc at hAllocOrig
            have h2 := (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).1
            have h1 := (Prod.mk.inj hAllocOrig).1
            rw [← h2, ← h1]
          have hNewOptLen : hNewOpt.allocs.length = stOpt.heap.allocs.length + 1 := by
            unfold Heap.alloc at hAllocOpt; rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).2]; simp
          have hNewOrigLen : hNewOrig.allocs.length = stOrig.heap.allocs.length + 1 := by
            unfold Heap.alloc at hAllocOrig; rw [← (Prod.mk.inj (Prod.mk.inj hAllocOrig).2).2]; simp
          have hGetAOpt : hNewOpt.get? idA = some (Alloc.empty (dropTrailingBroadcasts rawDimsA) esValA storageA) := by
            unfold Heap.alloc at hAllocOpt
            rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).2, hIdAEq]; unfold Heap.get?
            rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero]
          have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMOptAlloc hE
          have hBufRange : BufCoordMapInRange bufAOpt := by
            have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts rawDimsA) esValA storageA
            rw [hAllocOpt] at h; exact h
          have hEBody := envRel_set_buf_unmasked hEAlloc symA hBufRel (fun _ _ _ => trivial) hBufRange
            (fun id _ hBk hLt _ => by
              rw [hBufAOptVal] at hBk; simp only [BufBacking.alloc.injEq] at hBk
              subst id; rw [hIdAEq] at hLt; dsimp only at hLt; have := hSt.1.n0_le_opt; omega)
          have hTryInv : TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig
              esValA rawDimsA envOpt envOrig [symA] [symA]
              (fun id => if id == idA then some idAOrig else φ id)
              { stOpt with heap := hNewOpt } { stOrig with heap := hNewOrig }
              (envOpt.set symA (.buf bufAOpt)) (envOrig.set symA (.buf bufAOrig)) := {
            st_rel := ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
            env_rel := by simpa using hEBody
            n0_le_idA := by rw [hIdAEq]; exact hSt.1.n0_le_opt
            phi_idA := by simp
            symA_in_shadowed := List.mem_cons_self
            bufA_opt_val := hBufAOptVal
            bufA_orig_val := hBufAOrigVal
            esA_ge := hEsGe
            dimsA_ok := hDimsOk
            allocA_live := ⟨Alloc.empty (dropTrailingBroadcasts rawDimsA) esValA storageA, hGetAOpt, rfl, rfl, rfl, rfl⟩
            esA_eval_opt := fun st => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr
              ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOpt).1, rfl⟩
            dimsA_eval_opt := fun _ => evalDimExprs_state_indep rtEnv.exprFns (fun _ => true) hPDims hDOpt
            esA_eval_orig := fun st => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr
              ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOrig).1, rfl⟩
            dimsA_eval_orig := fun _ => evalDimExprs_state_indep rtEnv.exprFns (fun _ => true) hPDims hDimsOrig
            env_symA := ⟨by simp [Env.set_same], by simp [Env.set_same]⟩
            unshadowed_eq := fun v hv => by
              have hNe : v ≠ symA := fun h => hv (h ▸ List.mem_cons_self)
              exact ⟨Env.set_ne _ _ hNe, Env.set_ne _ _ hNe⟩
            idA_tracked := fun v rv hv hHas => by
              by_cases hvs : v = symA
              · subst v; exact List.mem_cons_self
              · rw [Env.set_ne _ _ hvs] at hv
                exact absurd hHas (envRel_fresh_id_absent hSt hE (by rw [hIdAEq]) v rv hv)
          }
          obtain ⟨φ', stBodyOpt, hBodyOpt, hStBody, hExtExcept, hMOptBody, hMOrigBody⟩ :=
            tryAliasTarget_complete hRef hPBody hTry hTryInv hBodyOrig
          obtain ⟨hStFinal, hExtFinal⟩ := stateRel_outer_alloc_drop hSt hStBody hExtExcept
            (by rw [hIdAEq]) (by rw [hIdAOrigEq]) hNewOptLen hNewOrigLen
          have hMOptAll : HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idA) :=
            heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOptAlloc hMOptBody) (by rw [hIdAEq])
          have hMOrigAll : HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idAOrig) :=
            heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hMOrigBody) (by rw [hIdAOrigEq])
          refine ⟨φ', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idA }, ?_,
            hStFinal, hExtFinal, hMOptAll, hMOrigAll⟩
          exact EvalStmtValid.allocate_ok hEsOpt hDOpt hEsGe hDimsOk hAllocOpt hBodyOpt

mutual

theorem aliasInPlaceStep_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} :
    ∀ {s s' : Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      AllCallsInSpec spec s →
      aliasInPlaceStep s = some s' →
      StateRel n₀ φ (fun _ _ => True) stOpt stOrig →
      EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt s' (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .allocate sym storage es dims body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_allocate] at hCalls
    unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      rw [hTry] at hStep; simp only [Option.some.injEq] at hStep; subst s'
      exact step_sound_alloc_direct hRef hP.1.1 hP.1.2 hP.2 hCalls hTry hSt hE hEv
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
      generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
      cases hEv with
      | allocate_fail _ _ _ => cases hOutEq
      | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
        rename_i st1Opt st2Opt esV rawDims idOpt bufOpt hNewOpt outBody
        cases outBody with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
        | ok stBodyOpt =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOpt'
          have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hE.val_rel
          rw [hEsOpt] at hEsR
          cases hEsOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig es with
          | error _ => rw [hEsOrig] at hEsR; cases hEsR
          | ok pEs =>
            rcases pEs with ⟨esOrig, st1Orig⟩
            rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
            have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
              (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel
            rw [hDimsOpt] at hDR
            cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dims 1 DimVal.unfolded with
            | error _ => rw [hDOrig] at hDR; cases hDR
            | ok pD =>
              rcases pD with ⟨dimsOrig, st2Orig⟩
              rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst rawDims
              rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts dimsOrig) esOrig storage with ⟨idOrig, bufOrig, hNewOrig⟩
              have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts dimsOrig) esOrig storage
              rw [hAllocOpt, hAllocOrig] at hAS
              rcases hAS with ⟨hHAlloc, hExtAlloc, hMOptAlloc, hMOrigAlloc, hBufRel, _⟩
              have hIdOptEq : idOpt = ⟨stOpt.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
              have hIdOrigEq : idOrig = ⟨stOrig.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
              have hBkOpt : bufOpt.backing = .alloc idOpt := by
                unfold Heap.alloc at hAllocOpt
                rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1, ← (Prod.mk.inj hAllocOpt).1]
              have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMOptAlloc hE
              have hEBody := envRel_set_buf_unmasked hEAlloc sym hBufRel (fun _ _ _ => trivial)
                (by have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts dimsOrig) esOrig storage; rw [hAllocOpt] at h; exact h)
                (fun id _ hBk hLt _ => by
                  rw [hBkOpt, BufBacking.alloc.injEq] at hBk; subst id; rw [hIdOptEq] at hLt; dsimp only at hLt
                  have := hSt.1.n0_le_opt; omega)
              obtain ⟨φ', stBodyOrig, hBodyOrig, hStBody, hExtBody, hMOptBody, hMOrigBody⟩ :=
                aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB
                  (stOpt := { stOpt with heap := hNewOpt }) (stOrig := { stOrig with heap := hNewOrig })
                  ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩ (by simpa using hEBody) hBodyOpt
              have hφId : φ' idOpt = some idOrig := hExtBody.1 idOpt idOrig (by simp)
              have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφId (by rw [hIdOptEq]; exact hSt.1.n0_le_opt)
              have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
              refine ⟨φ', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idOrig },
                .allocate_ok (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig) hEsGe hDimsOk hAllocOrig hBodyOrig,
                ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩,
                phiExt_trans (heapMetaPreserved_length_le hMOptAlloc) (heapMetaPreserved_length_le hMOrigAlloc) hExtAlloc hExtBody,
                heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOptAlloc hMOptBody) (by rw [hIdOptEq]),
                heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hMOrigBody) (by rw [hIdOrigEq])⟩
  | .letStmt lets body isCl isCo maxS, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_let] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | let_stmt hLetsOpt hBodyOpt =>
      rename_i envOpt₁ st1Opt
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hE.val_rel
      rw [hLetsOpt] at hLR
      cases hLetsOrig : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig stOrig lets with
      | error _ => rw [hLetsOrig] at hLR; cases hLR
      | ok pOrig =>
        rcases pOrig with ⟨envOrig₁, st1Orig⟩
        rw [hLetsOrig] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hE' := envRel_applyLetEnv isCl hP.1 (by rfl) hE hLetsOpt hLetsOrig
        have hENil : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (applyLetEnv lets envOpt₁ isCl) (applyLetEnv lets envOrig₁ isCl) := by
          cases isCl <;> simpa using hE'
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt hENil hBodyOpt
        have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
        exact ⟨φ', stOrig', .let_stmt (by rw [hFn]; exact hLetsOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .block stmts, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨stmts', hStepL, rfl⟩
    cases hEv with
    | block hEvL =>
      obtain ⟨φ', stOrig', hOrigL, hSt', hExt, hM1, hM2⟩ :=
        aliasInPlaceStepList_sound_to_spec hRef hP hCalls hStepL hSt hE hEvL
      exact ⟨φ', stOrig', .block hOrigL, hSt', hExt, hM1, hM2⟩
  | .loop sym mw bounds step? body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_loop] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | loop hMwOpt hBndOpt hStepOpt hIters hLoopOpt =>
      rename_i st1Opt st2Opt st3Opt mwV stepV ivV iters
      have hMwR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1.1.1 hE.val_rel
      rw [hMwOpt] at hMwR
      cases hMwOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig mw with
      | error _ => rw [hMwOrig] at hMwR; cases hMwR
      | ok pMw =>
        rcases pMw with ⟨mwOrig, st1Orig⟩
        rw [hMwOrig] at hMwR; rcases hMwR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hBndR := evalIntervalExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) hP.1.1.2 hE.val_rel
        rw [hBndOpt] at hBndR
        cases hBndOrig : evalIntervalExpr rtEnv.exprFns (fun _ => true) envOrig stOrig bounds with
        | error _ => rw [hBndOrig] at hBndR; cases hBndR
        | ok pBnd =>
          rcases pBnd with ⟨ivOrig, st2Orig⟩
          rw [hBndOrig] at hBndR; rcases hBndR with ⟨hIvEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst ivV
          have hStpR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) 1 hP.1.2 hE.val_rel
          rw [hStepOpt] at hStpR
          cases hStpOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig step? 1 with
          | error _ => rw [hStpOrig] at hStpR; cases hStpR
          | ok pStp =>
            rcases pStp with ⟨stpOrig, st3Orig⟩
            rw [hStpOrig] at hStpR; rcases hStpR with ⟨hStpEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst stepV
            have hItersRun : ∀ (xs : List Int) (φ0 : AllocId → Option AllocId) (sO sR : RuntimeState),
                StateRel n₀ φ0 (fun _ _ => True) sO sR →
                EnvRel n₀ φ0 (fun _ _ => True) [] sO.heap envOpt envOrig →
                EvalLoopIters rtEnv envOpt sO sym body' xs (.ok stOpt') →
                ∃ φ' sR',
                  EvalLoopIters (rtEnvSpec opEnv) envOrig sR sym body xs (.ok sR') ∧
                  StateRel n₀ φ' (fun _ _ => True) stOpt' sR' ∧
                  PhiExt sO.heap sR.heap φ0 φ' ∧
                  HeapMetaPreserved sO.heap stOpt'.heap ∧
                  HeapMetaPreserved sR.heap sR'.heap := by
              intro xs; induction xs with
              | nil =>
                intro φ0 sO sR hSt0 _ hL
                cases hL
                exact ⟨φ0, sR, .nil envOrig sR sym body, hSt0, phiExt_refl _ _ _,
                  heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
              | cons i rest ih =>
                intro φ0 sO sR hSt0 hE0 hL
                cases hL with
                | cons_ok hIter hRest =>
                  have hEi : EnvRel n₀ φ0 (fun _ _ => True) [] sO.heap (envOpt.set sym (.int i)) (envOrig.set sym (.int i)) := by
                    simpa using envRel_set_int hE0 sym i
                  obtain ⟨φ1, sR1, hIterOrig, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
                    aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt0 hEi hIter
                  have hE1 := envRel_of_step hSt0.1.n0_le_opt hSt0.1.mask_fresh hExt1 hM1Opt hE0
                  obtain ⟨φ2, sR2, hRestOrig, hSt2, hExt2, hM2Opt, hM2Orig⟩ := ih φ1 _ sR1 hSt1 hE1 hRest
                  exact ⟨φ2, sR2, .cons_ok hIterOrig hRestOrig, hSt2,
                    phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
                    heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
            obtain ⟨φ', stOrig', hLoopOrig, hSt', hExt, hM1, hM2⟩ := hItersRun iters φ stOpt stOrig hSt hE hLoopOpt
            have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
            exact ⟨φ', stOrig', .loop (by rw [hFn]; exact hMwOrig) (by rw [hFn]; exact hBndOrig)
              (by rw [hFn]; exact hStpOrig) hIters hLoopOrig, hSt', hExt, hM1, hM2⟩
  | .makeBuffer sym baseE? esE? dims body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_makeBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
      rename_i st1Opt st2Opt st3Opt esV baseOpt? rawDims bufOpt
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hE.val_rel
      rw [hEsOpt] at hEsR
      cases hEsOrig : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig esE? 0 with
      | error _ => rw [hEsOrig] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOrig, st1Orig⟩
        rw [hEsOrig] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esV
        obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
          basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hE baseE? baseOpt?
            hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOpt)
        subst st2Opt
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel
        rw [hDimsOpt] at hDR
        cases hDOrig : evalDimExprs rtEnv.exprFns (fun _ => true) envOrig stOrig dims 1 DimVal.unfolded with
        | error _ => rw [hDOrig] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOrig, st3Orig⟩
          rw [hDOrig] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst rawDims
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esOrig dimsOrig (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOpt] at hMR
          cases hBuildOrig : buildMakeBufferVal baseOrig? esOrig dimsOrig with
          | error _ => rw [hBuildOrig] at hMR; cases hMR
          | ok bufOrig =>
            rw [hBuildOrig] at hMR
            have hValOrig : bufOrig.validate = true := by
              unfold BufferVal.validate at hValOpt ⊢; rw [← hMR.1, ← hMR.2.1]; exact hValOpt
            have hEBody := envRel_set_buf_unmasked hE sym hMR (fun _ _ _ => trivial)
              (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                · rw [hN] at hBk; cases hBk
                · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
            obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
              aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt (by simpa using hEBody) hBodyOpt
            have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
            refine ⟨φ', stOrig',
              .makeBuffer_ok (by rw [hFn]; exact hEsOrig) ?_ (by rw [hFn]; exact hDOrig) hBuildOrig hValOrig hBodyOrig,
              hSt', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOrig
            | some be => rcases hBaseOrig with ⟨bv, hbv, hEq⟩; exact ⟨bv, by rw [hFn]; exact hbv, hEq⟩
  | .cloneBuffer sym src body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cloneBuffer hLOpt hBodyOpt =>
      rename_i srcOpt
      have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) (fun h => h) (fun h => h)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_sound_to_spec hRef hP hCalls hStepB hSt (by simpa [varIn] using hE') hBodyOpt
        exact ⟨φ', stOrig', .cloneBuffer hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cropBuffer hLOpt hBndOpt hBodyOpt =>
      rename_i st1Opt srcOpt evBnds
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel
      rw [hBndOpt] at hBR
      cases hBndOrig : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOrig stOrig bounds with
      | error _ => rw [hBndOrig] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOrig, st1Orig⟩
        rw [hBndOrig] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBnds
        have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBndsOrig)
            (fun _ hBk => (backing_of_cropBuffer srcOpt evBndsOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_cropBuffer hM evBndsOrig) (fun hR => bufCoordMapInRange_cropBuffer hR evBndsOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using hE') hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .cropBuffer hLOrig (by rw [hFn]; exact hBndOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_cropDim] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cropDim hLOpt hIvOpt hBodyOpt =>
      rename_i st1Opt srcOpt ivV
      have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) (srcOpt.dim dim).bounds hP.1 hE.val_rel
        rw [hIvOpt] at hIvR
        cases hIvOrig : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOrig stOrig bounds (srcOpt.dim dim).bounds with
        | error _ => rw [hIvOrig] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOrig, st1Orig⟩
          rw [hIvOrig] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivV
          rw [hDimEq] at hIvOrig
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivOrig.min ivOrig.max)
            (fun _ hBk => (backing_of_cropDim srcOpt dim ivOrig.min ivOrig.max).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_cropDim hM dim ivOrig.min ivOrig.max) (fun hR => bufCoordMapInRange_cropDim hR dim ivOrig.min ivOrig.max)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using hE') hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .cropDim hLOrig (by rw [hFn]; exact hIvOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | sliceBuffer hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVals
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hE.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOrig stOrig atCoords with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVals
        have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atOrig)
            (fun _ hBk => (backing_of_sliceBuffer srcOpt atOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_sliceBuffer hM hLR.2.2.1 atOrig) (fun hR => bufCoordMapInRange_sliceBuffer hR atOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using hE') hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .sliceBuffer hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    rw [allCallsInSpec_sliceDim] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | sliceDim hLOpt hAtOpt hBodyOpt =>
      rename_i st1Opt srcOpt atVal
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel
      rw [hAtOpt] at hAtR
      cases hAtOrig : evalIntExpr rtEnv.exprFns (fun _ => true) envOrig stOrig atCoord with
      | error _ => rw [hAtOrig] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOrig, st1Orig⟩
        rw [hAtOrig] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atVal
        have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
        cases hLOrig : envOrig.lookupBuf src with
        | none => rw [hLOrig] at hLR; cases hLR
        | some srcOrig =>
          rw [hLOrig] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atOrig)
            (fun _ hBk => (backing_of_sliceDim srcOpt dim atOrig).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_sliceDim hM hLR.2.2.1 dim atOrig) (fun hR => bufCoordMapInRange_sliceDim hR dim atOrig)
          obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using hE') hBodyOpt
          have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
          exact ⟨φ', stOrig', .sliceDim hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .transpose sym src perm body, s', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | transpose hLOpt hBodyOpt =>
      rename_i srcOpt
      have hLR := envRel_lookupBuf hE src; rw [hLOpt] at hLR
      cases hLOrig : envOrig.lookupBuf src with
      | none => rw [hLOrig] at hLR; cases hLR
      | some srcOrig =>
        rw [hLOrig] at hLR
        have hE' := envRel_set_buf_unmasked hE sym (bufRel_transpose hLR.1 perm)
          (fun _ _ _ => trivial) (bufCoordMapInRange_transpose srcOpt perm)
          (fun id a hBk hLt hG => hLR.2.2.2 id a hBk hLt hG)
        obtain ⟨φ', stOrig', hBodyOrig, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_sound_to_spec hRef hP hCalls hStepB hSt (by simpa using hE') hBodyOpt
        exact ⟨φ', stOrig', .transpose hLOrig hBodyOrig, hSt', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .check _, _, _, _, _, _, _, _, _, _, hStep, _, _, _ => by simp [aliasInPlaceStep] at hStep

theorem aliasInPlaceStepList_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} :
    ∀ {ss ss' : List Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq ss = true →
      AllCallsInSpecList spec ss →
      aliasInPlaceStepList ss = some ss' →
      StateRel n₀ φ (fun _ _ => True) stOpt stOrig →
      EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig →
      EvalStmts rtEnv envOpt stOpt ss' (.ok stOpt') →
      ∃ φ' stOrig',
        EvalStmts (rtEnvSpec opEnv) envOrig stOrig ss (.ok stOrig') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, _, _, hStep, _, _, _ => by cases hStep
  | s :: rest, ss', φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hStep, hSt, hE, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs] at hStep; simp only [Option.some.injEq] at hStep; subst ss'
      cases hEv with
      | cons_ok hS hRest =>
        obtain ⟨φ1, stOrig1, hSOrig, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
          aliasInPlaceStep_sound_to_spec hRef hP.1 hCalls.1 hs hSt hE hS
        have hE1 := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE
        obtain ⟨φ2, stOrig2, hRestOrig, hSt2, hExt2, hM2Opt, hM2Orig⟩ :=
          evalStmts_lockstep_sound_to_spec hRef hP.2 hCalls.2 (stmtListNoMaskEscape_nil hP.2) hSt1 hE1 hRest
        exact ⟨φ2, stOrig2, .cons_ok hSOrig hRestOrig, hSt2,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hStepR, rfl⟩
      cases hEv with
      | cons_ok hS hRest =>
        obtain ⟨φ1, stOrig1, hSOrig, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
          evalStmt_lockstep_sound_to_spec hRef hP.1 hCalls.1 (stmtNoMaskEscape_nil hP.1) hSt hE hS
        have hE1 := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE
        obtain ⟨φ2, stOrig2, hRestOrig, hSt2, hExt2, hM2Opt, hM2Orig⟩ :=
          aliasInPlaceStepList_sound_to_spec hRef hP.2 hCalls.2 hStepR hSt1 hE1 hRest
        exact ⟨φ2, stOrig2, .cons_ok hSOrig hRestOrig, hSt2,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

end

mutual

theorem aliasInPlaceStep_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} :
    ∀ {s s' : Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      aliasInPlaceStep s = some s' →
      StateRel n₀ φ (fun _ _ => True) stOpt stOrig →
      EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtValid opEnv spec rtEnv envOpt stOpt s' (.ok stOpt') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .allocate sym storage es dims body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      rw [hTry] at hStep; simp only [Option.some.injEq] at hStep; subst s'
      exact step_complete_alloc_direct hRef hP.1.1 hP.1.2 hP.2 hTry hSt hE hEv
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
      generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
      cases hEv with
      | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
        rename_i st1Orig st2Orig esV rawDims idOrig bufOrig hNewOrig outBody
        cases outBody with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
        | ok stBodyOrig =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOrig'
          have hEsR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hE.val_rel
          rw [hEsOrig] at hEsR
          cases hEsOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt es with
          | error _ => rw [hEsOpt] at hEsR; cases hEsR
          | ok pEs =>
            rcases pEs with ⟨esOpt, st1Opt⟩
            rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
            have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
              (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel
            rw [hDimsOrig] at hDR
            cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dims 1 DimVal.unfolded with
            | error _ => rw [hDOpt] at hDR; cases hDR
            | ok pD =>
              rcases pD with ⟨dimsOpt, st2Opt⟩
              rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst dimsOpt
              rcases hAllocOpt : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) esV storage with ⟨idOpt, bufOpt, hNewOpt⟩
              have hAS := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts rawDims) esV storage
              rw [hAllocOpt, hAllocOrig] at hAS
              rcases hAS with ⟨hHAlloc, hExtAlloc, hMOptAlloc, hMOrigAlloc, hBufRel, _⟩
              have hIdOptEq : idOpt = ⟨stOpt.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOpt; exact (Prod.mk.inj hAllocOpt).1.symm
              have hIdOrigEq : idOrig = ⟨stOrig.heap.allocs.length⟩ := by
                unfold Heap.alloc at hAllocOrig; exact (Prod.mk.inj hAllocOrig).1.symm
              have hBkOpt : bufOpt.backing = .alloc idOpt := by
                unfold Heap.alloc at hAllocOpt
                rw [← (Prod.mk.inj (Prod.mk.inj hAllocOpt).2).1, ← (Prod.mk.inj hAllocOpt).1]
              have hEAlloc := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExtAlloc hMOptAlloc hE
              have hEBody := envRel_set_buf_unmasked hEAlloc sym hBufRel (fun _ _ _ => trivial)
                (by have h := bufCoordMapInRange_alloc stOpt.heap (dropTrailingBroadcasts rawDims) esV storage; rw [hAllocOpt] at h; exact h)
                (fun id _ hBk hLt _ => by
                  rw [hBkOpt, BufBacking.alloc.injEq] at hBk; subst id; rw [hIdOptEq] at hLt; dsimp only at hLt
                  have := hSt.1.n0_le_opt; omega)
              obtain ⟨φ', stBodyOpt, hBodyOpt, hStBody, hExtBody, hMOptBody, hMOrigBody⟩ :=
                aliasInPlaceStep_complete hRef hP.2 hStepB
                  (stOpt := { stOpt with heap := hNewOpt }) (stOrig := { stOrig with heap := hNewOrig })
                  ⟨hHAlloc, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩ (by simpa using hEBody) hBodyOrig
              have hφId : φ' idOpt = some idOrig := hExtBody.1 idOpt idOrig (by simp)
              have hHFree := heapRel_freeIfAlive_sync hStBody.1 hφId (by rw [hIdOptEq]; exact hSt.1.n0_le_opt)
              exact ⟨φ', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idOpt },
                .allocate_ok hEsOpt hDOpt hEsGe hDimsOk hAllocOpt hBodyOpt,
                ⟨hHFree, hStBody.2.1, hStBody.2.2.1, hStBody.2.2.2⟩,
                phiExt_trans (heapMetaPreserved_length_le hMOptAlloc) (heapMetaPreserved_length_le hMOrigAlloc) hExtAlloc hExtBody,
                heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOptAlloc hMOptBody) (by rw [hIdOptEq]),
                heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hMOrigBody) (by rw [hIdOrigEq])⟩
  | .letStmt lets body isCl isCo maxS, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_let] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | let_stmt hLetsOrig hBodyOrig =>
      rename_i envOrig₁ st1Orig
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hE.val_rel
      rw [hLetsOrig] at hLR
      cases hLetsOpt : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt stOpt lets with
      | error _ => rw [hLetsOpt] at hLR; cases hLR
      | ok pOpt =>
        rcases pOpt with ⟨envOpt₁, st1Opt⟩
        rw [hLetsOpt] at hLR; rcases hLR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hE' := envRel_applyLetEnv isCl hP.1 (by rfl) hE hLetsOpt hLetsOrig
        have hENil : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (applyLetEnv lets envOpt₁ isCl) (applyLetEnv lets envOrig₁ isCl) := by
          cases isCl <;> simpa using hE'
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_complete hRef hP.2 hStepB hSt hENil hBodyOrig
        exact ⟨φ', stOpt', .let_stmt hLetsOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .block stmts, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_block] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨stmts', hStepL, rfl⟩
    cases hEv with
    | block hEvL =>
      obtain ⟨φ', stOpt', hOptL, hSt', hExt, hM1, hM2⟩ :=
        aliasInPlaceStepList_complete hRef hP hStepL hSt hE hEvL
      exact ⟨φ', stOpt', .block hOptL, hSt', hExt, hM1, hM2⟩
  | .loop sym mw bounds step? body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_loop] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | loop hMwOrig hBndOrig hStepOrig hIters hLoopOrig =>
      rename_i st1Orig st2Orig st3Orig mwV stepV ivV iters
      have hMwR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1.1.1 hE.val_rel
      rw [hMwOrig] at hMwR
      cases hMwOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt mw with
      | error _ => rw [hMwOpt] at hMwR; cases hMwR
      | ok pMw =>
        rcases pMw with ⟨mwOpt, st1Opt⟩
        rw [hMwOpt] at hMwR; rcases hMwR with ⟨_, hS1, hT1⟩; subst st1Opt; subst st1Orig
        have hBndR := evalIntervalExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) hP.1.1.2 hE.val_rel
        rw [hBndOrig] at hBndR
        cases hBndOpt : evalIntervalExpr rtEnv.exprFns (fun _ => true) envOpt stOpt bounds with
        | error _ => rw [hBndOpt] at hBndR; cases hBndR
        | ok pBnd =>
          rcases pBnd with ⟨ivOpt, st2Opt⟩
          rw [hBndOpt] at hBndR; rcases hBndR with ⟨hIvEq, hS2, hT2⟩; subst st2Opt; subst st2Orig; subst ivOpt
          have hStpR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
            (stOpt := stOpt) (stOrig := stOrig) 1 hP.1.2 hE.val_rel
          rw [hStepOrig] at hStpR
          cases hStpOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt step? 1 with
          | error _ => rw [hStpOpt] at hStpR; cases hStpR
          | ok pStp =>
            rcases pStp with ⟨stpOpt, st3Opt⟩
            rw [hStpOpt] at hStpR; rcases hStpR with ⟨hStpEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst stpOpt
            have hItersRun : ∀ (xs : List Int) (φ0 : AllocId → Option AllocId) (sO sR : RuntimeState),
                StateRel n₀ φ0 (fun _ _ => True) sO sR →
                EnvRel n₀ φ0 (fun _ _ => True) [] sO.heap envOpt envOrig →
                EvalLoopItersValid opEnv spec rtEnv envOrig sR sym body xs (.ok stOrig') →
                ∃ φ' sO',
                  EvalLoopItersValid opEnv spec rtEnv envOpt sO sym body' xs (.ok sO') ∧
                  StateRel n₀ φ' (fun _ _ => True) sO' stOrig' ∧
                  PhiExt sO.heap sR.heap φ0 φ' ∧
                  HeapMetaPreserved sO.heap sO'.heap ∧
                  HeapMetaPreserved sR.heap stOrig'.heap := by
              intro xs; induction xs with
              | nil =>
                intro φ0 sO sR hSt0 _ hL
                cases hL
                exact ⟨φ0, sO, .nil envOpt sO sym body', hSt0, phiExt_refl _ _ _,
                  heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
              | cons i rest ih =>
                intro φ0 sO sR hSt0 hE0 hL
                cases hL with
                | cons_ok hIter hRest =>
                  have hEi : EnvRel n₀ φ0 (fun _ _ => True) [] sO.heap (envOpt.set sym (.int i)) (envOrig.set sym (.int i)) := by
                    simpa using envRel_set_int hE0 sym i
                  obtain ⟨φ1, sO1, hIterOpt, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
                    aliasInPlaceStep_complete hRef hP.2 hStepB hSt0 hEi hIter
                  have hE1 := envRel_of_step hSt0.1.n0_le_opt hSt0.1.mask_fresh hExt1 hM1Opt hE0
                  obtain ⟨φ2, sO2, hRestOpt, hSt2, hExt2, hM2Opt, hM2Orig⟩ := ih φ1 sO1 _ hSt1 hE1 hRest
                  exact ⟨φ2, sO2, .cons_ok hIterOpt hRestOpt, hSt2,
                    phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
                    heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
            obtain ⟨φ', stOpt', hLoopOpt, hSt', hExt, hM1, hM2⟩ := hItersRun iters φ stOpt stOrig hSt hE hLoopOrig
            exact ⟨φ', stOpt', .loop hMwOpt hBndOpt hStpOpt hIters hLoopOpt, hSt', hExt, hM1, hM2⟩
  | .makeBuffer sym baseE? esE? dims body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
      rename_i st1Orig st2Orig st3Orig esV baseOrig? rawDims bufOrig
      have hEsR := evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hE.val_rel
      rw [hEsOrig] at hEsR
      cases hEsOpt : evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt esE? 0 with
      | error _ => rw [hEsOpt] at hEsR; cases hEsR
      | ok pEs =>
        rcases pEs with ⟨esOpt, st1Opt⟩
        rw [hEsOpt] at hEsR; rcases hEsR with ⟨hEsEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst esOpt
        obtain ⟨baseOpt?, hSt2Eq, hBaseOpt, hBaseRel, hBaseProps⟩ :=
          basePair_complete rtEnv.exprFns (fun _ => true) hE baseE? baseOrig?
            hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOrig)
        subst st2Orig
        have hDR := evalDimExprs_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel
        rw [hDimsOrig] at hDR
        cases hDOpt : evalDimExprs rtEnv.exprFns (fun _ => true) envOpt stOpt dims 1 DimVal.unfolded with
        | error _ => rw [hDOpt] at hDR; cases hDR
        | ok pD =>
          rcases pD with ⟨dimsOpt, st3Opt⟩
          rw [hDOpt] at hDR; rcases hDR with ⟨hDEq, hS3, hT3⟩; subst st3Opt; subst st3Orig; subst dimsOpt
          have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
            esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
          rw [hBuildOrig] at hMR
          cases hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims with
          | error _ => rw [hBuildOpt] at hMR; cases hMR
          | ok bufOpt =>
            rw [hBuildOpt] at hMR
            have hValOpt : bufOpt.validate = true := by
              unfold BufferVal.validate at hValOrig ⊢; rw [hMR.1, hMR.2.1]; exact hValOrig
            have hEBody := envRel_set_buf_unmasked hE sym hMR (fun _ _ _ => trivial)
              (bufCoordMapInRange_makeBuffer hBuildOpt) (fun id a hBk hLt hG => by
                rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
                · rw [hN] at hBk; cases hBk
                · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
            obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
              aliasInPlaceStep_complete hRef hP.2 hStepB hSt (by simpa using hEBody) hBodyOrig
            refine ⟨φ', stOpt', .makeBuffer_ok hEsOpt ?_ hDOpt hBuildOpt hValOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
            cases baseE? with
            | none => exact hBaseOpt
            | some _ => exact hBaseOpt
  | .cloneBuffer sym src body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cloneBuffer hLOrig hBodyOrig =>
      rename_i srcOrig
      have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_clone hLR.1)
          (fun _ h => h) (fun h => h) (fun h => h)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_complete hRef hP hStepB hSt (by simpa [varIn] using hE') hBodyOrig
        exact ⟨φ', stOpt', .cloneBuffer hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .cropBuffer sym src bounds body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cropBuffer hLOrig hBndOrig hBodyOrig =>
      rename_i st1Orig srcOrig evBnds
      have hBR := evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel
      rw [hBndOrig] at hBR
      cases hBndOpt : evalOptIntervalList rtEnv.exprFns (fun _ => true) envOpt stOpt bounds with
      | error _ => rw [hBndOpt] at hBR; cases hBR
      | ok pB =>
        rcases pB with ⟨evBndsOpt, st1Opt⟩
        rw [hBndOpt] at hBR; rcases hBR with ⟨hBEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst evBndsOpt
        have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropBuffer hLR.1 evBnds)
            (fun _ hBk => (backing_of_cropBuffer srcOpt evBnds).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_cropBuffer hM evBnds) (fun hR => bufCoordMapInRange_cropBuffer hR evBnds)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_complete hRef hP.2 hStepB hSt (by simpa [varIn] using hE') hBodyOrig
          exact ⟨φ', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .cropDim sym src dim bounds body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | cropDim hLOrig hIvOrig hBodyOrig =>
      rename_i st1Orig srcOrig ivV
      have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hLR.1.2.1]
        have hIvR := evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
          (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hE.val_rel
        rw [hIvOrig] at hIvR
        cases hIvOpt : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOpt stOpt bounds (srcOrig.dim dim).bounds with
        | error _ => rw [hIvOpt] at hIvR; cases hIvR
        | ok pIv =>
          rcases pIv with ⟨ivOpt, st1Opt⟩
          rw [hIvOpt] at hIvR; rcases hIvR with ⟨hIvEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst ivOpt
          rw [← hDimEq] at hIvOpt
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_cropDim hLR.1 dim ivV.min ivV.max)
            (fun _ hBk => (backing_of_cropDim srcOpt dim ivV.min ivV.max).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_cropDim hM dim ivV.min ivV.max) (fun hR => bufCoordMapInRange_cropDim hR dim ivV.min ivV.max)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_complete hRef hP.2 hStepB hSt (by simpa [varIn] using hE') hBodyOrig
          exact ⟨φ', stOpt', .cropDim hLOpt hIvOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .sliceBuffer sym src atCoords body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | sliceBuffer hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVals
      have hAtR := evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hE.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalOptIntExprList rtEnv.exprFns (fun _ => true) envOpt stOpt atCoords with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceBuffer hLR.1 atVals)
            (fun _ hBk => (backing_of_sliceBuffer srcOpt atVals).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_sliceBuffer hM hLR.2.2.1 atVals) (fun hR => bufCoordMapInRange_sliceBuffer hR atVals)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_complete hRef hP.2 hStepB hSt (by simpa [varIn] using hE') hBodyOrig
          exact ⟨φ', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .sliceDim sym src dim atCoord body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; simp only [Bool.and_eq_true] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | sliceDim hLOrig hAtOrig hBodyOrig =>
      rename_i st1Orig srcOrig atVal
      have hAtR := evalIntExpr_rel rtEnv.exprFns (fun _ => true) (envOpt := envOpt) (envOrig := envOrig)
        (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel
      rw [hAtOrig] at hAtR
      cases hAtOpt : evalIntExpr rtEnv.exprFns (fun _ => true) envOpt stOpt atCoord with
      | error _ => rw [hAtOpt] at hAtR; cases hAtR
      | ok pA =>
        rcases pA with ⟨atOpt, st1Opt⟩
        rw [hAtOpt] at hAtR; rcases hAtR with ⟨hAEq, hS1, hT1⟩; subst st1Opt; subst st1Orig; subst atOpt
        have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
        cases hLOpt : envOpt.lookupBuf src with
        | none => rw [hLOpt] at hLR; cases hLR
        | some srcOpt =>
          rw [hLOpt] at hLR
          have hE' := envRel_set_view_buf (sym := sym) hE hLOpt hLOrig (bufRel_sliceDim hLR.1 dim atVal)
            (fun _ hBk => (backing_of_sliceDim srcOpt dim atVal).elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk))
            (fun hM => bufMaskOk_sliceDim hM hLR.2.2.1 dim atVal) (fun hR => bufCoordMapInRange_sliceDim hR dim atVal)
          obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
            aliasInPlaceStep_complete hRef hP.2 hStepB hSt (by simpa [varIn] using hE') hBodyOrig
          exact ⟨φ', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .transpose sym src perm body, s', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    rw [stmtIsPureSeq_transpose] at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hStepB, rfl⟩
    cases hEv with
    | transpose hLOrig hBodyOrig =>
      rename_i srcOrig
      have hLR := envRel_lookupBuf hE src; rw [hLOrig] at hLR
      cases hLOpt : envOpt.lookupBuf src with
      | none => rw [hLOpt] at hLR; cases hLR
      | some srcOpt =>
        rw [hLOpt] at hLR
        have hE' := envRel_set_buf_unmasked hE sym (bufRel_transpose hLR.1 perm)
          (fun _ _ _ => trivial) (bufCoordMapInRange_transpose srcOpt perm)
          (fun id a hBk hLt hG => hLR.2.2.2 id a hBk hLt hG)
        obtain ⟨φ', stOpt', hBodyOpt, hSt', hExt, hM1, hM2⟩ :=
          aliasInPlaceStep_complete hRef hP hStepB hSt (by simpa using hE') hBodyOrig
        exact ⟨φ', stOpt', .transpose hLOpt hBodyOpt, hSt', hExt, hM1, hM2⟩
  | .nop, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .callStmt _ _ _ _ _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, hStep, _, _, _
  | .check _, _, _, _, _, _, _, _, _, hStep, _, _, _ => by simp [aliasInPlaceStep] at hStep

theorem aliasInPlaceStepList_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} :
    ∀ {ss ss' : List Stmt} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq ss = true →
      aliasInPlaceStepList ss = some ss' →
      StateRel n₀ φ (fun _ _ => True) stOpt stOrig →
      EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig →
      EvalStmtsValid opEnv spec rtEnv envOrig stOrig ss (.ok stOrig') →
      ∃ φ' stOpt',
        EvalStmtsValid opEnv spec rtEnv envOpt stOpt ss' (.ok stOpt') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, _, hStep, _, _, _ => by cases hStep
  | s :: rest, ss', φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hStep, hSt, hE, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs] at hStep; simp only [Option.some.injEq] at hStep; subst ss'
      cases hEv with
      | cons_ok hS hRest =>
        obtain ⟨φ1, stOpt1, hSOpt, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
          aliasInPlaceStep_complete hRef hP.1 hs hSt hE hS
        have hE1 := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE
        obtain ⟨φ2, stOpt2, hRestOpt, hSt2, hExt2, hM2Opt, hM2Orig⟩ :=
          evalStmtsValid_lockstep_complete hRef hP.2 (stmtListNoMaskEscape_nil hP.2) hSt1 hE1 hRest
        exact ⟨φ2, stOpt2, .cons_ok hSOpt hRestOpt, hSt2,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hStepR, rfl⟩
      cases hEv with
      | cons_ok hS hRest =>
        obtain ⟨φ1, stOpt1, hSOpt, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
          evalStmtValid_lockstep_complete hRef hP.1 (stmtNoMaskEscape_nil hP.1) hSt hE hS
        have hE1 := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE
        obtain ⟨φ2, stOpt2, hRestOpt, hSt2, hExt2, hM2Opt, hM2Orig⟩ :=
          aliasInPlaceStepList_complete hRef hP.2 hStepR hSt1 hE1 hRest
        exact ⟨φ2, stOpt2, .cons_ok hSOpt hRestOpt, hSt2,
          phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

end

/-- Well-formedness of the initial runtime environment at pipeline entry: every referenced
    heap allocation is currently live, and every buffer has an in-range `CoordMap`. -/
def EnvInitOk (h : Heap) (env : Env) : Prop :=
  ∀ v rv, env v = some rv →
    (∀ id, ValHasAllocId id rv → h.isLive id = true) ∧
    (∀ b, rv = .buf b → BufCoordMapInRange b)

theorem envRel_init {h : Heap} {env : Env} (hInit : EnvInitOk h env) :
    EnvRel h.allocs.length (fun id => if id.id < h.allocs.length then some id else none)
      (fun _ _ => True) [] h env env where
  val_rel := fun v => by
    cases hv : env v with
    | none => trivial
    | some rv =>
      have hLive := (hInit v rv hv).1
      cases rv with
      | int _ => rfl
      | task _ => rfl
      | buf b =>
        refine ⟨rfl, rfl, rfl, ?_⟩
        cases hbk : b.backing with
        | none => trivial
        | const _ => rfl
        | alloc id =>
          have hL : h.isLive id = true := hLive id (by simp [ValHasAllocId, hbk])
          unfold Heap.isLive at hL
          cases hG : h.get? id with
          | none => rw [hG] at hL; cases hL
          | some a =>
            have hLt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hG).1
            simp [BackingRel, hLt]
      | ptr p =>
        cases p with
        | none => trivial
        | some q =>
          refine ⟨rfl, ?_⟩
          cases hbk : q.backing with
          | none => trivial
          | const _ => rfl
          | alloc id =>
            have hL : h.isLive id = true := hLive id (by simp [ValHasAllocId, hbk])
            unfold Heap.isLive at hL
            cases hG : h.get? id with
            | none => rw [hG] at hL; cases hL
            | some a =>
              have hLt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hG).1
              simp [BackingRel, hLt]
  mask_ok := fun _ _ _ _ _ _ _ _ _ => trivial
  tracked_ok := fun _ _ _ _ _ _ _ => trivial
  range_ok := fun v b hv => (hInit v (.buf b) hv).2 b rfl
  init_live := fun v rv id a hv hHas _ hG => by
    have hL := (hInit v rv hv).1 id hHas
    unfold Heap.isLive at hL; rw [hG] at hL; exact hL

theorem aliasInPlaceLoop_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) :
    ∀ (fuel : Nat) {s : Stmt} {env : Env} {st₀ stOpt' : RuntimeState},
      stmtIsPureSeq s = true →
      AllCallsInSpec spec s →
      EnvInitOk st₀.heap env →
      EvalStmt rtEnv env st₀ (aliasInPlaceLoop fuel s) (.ok stOpt') →
      ∃ stOrig',
        EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok stOrig') ∧
        (∀ id : AllocId, id.id < st₀.heap.allocs.length → stOpt'.heap.get? id = stOrig'.heap.get? id) ∧
        stOpt'.sems = stOrig'.sems ∧
        stOpt'.trace = stOrig'.trace ∧
        stOpt'.nextTraceToken = stOrig'.nextTraceToken
  | 0, s, env, st₀, stOpt', hP, hCalls, hInit, hEv => by
    unfold aliasInPlaceLoop at hEv
    obtain ⟨_, stOrig', hOrig, hSt', _, _, _⟩ :=
      evalStmt_lockstep_sound_to_spec hRef hP hCalls (stmtNoMaskEscape_nil hP)
        ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hEv
    exact ⟨stOrig', hOrig, fun id hid => (hSt'.1.init_fixed id hid).2.2,
      hSt'.2.1, hSt'.2.2.1, hSt'.2.2.2⟩
  | fuel + 1, s, env, st₀, stOpt', hP, hCalls, hInit, hEv => by
    unfold aliasInPlaceLoop at hEv
    cases hStep : aliasInPlaceStep s with
    | none =>
      rw [hStep] at hEv
      obtain ⟨_, stOrig', hOrig, hSt', _, _, _⟩ :=
        evalStmt_lockstep_sound_to_spec hRef hP hCalls (stmtNoMaskEscape_nil hP)
          ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hEv
      exact ⟨stOrig', hOrig, fun id hid => (hSt'.1.init_fixed id hid).2.2,
        hSt'.2.1, hSt'.2.2.1, hSt'.2.2.2⟩
    | some s' =>
      rw [hStep] at hEv
      have hPres := aliasInPlaceStep_preserves spec s s' hStep
      obtain ⟨stMid', hMid, hEq1, hSems1, hTr1, hTok1⟩ :=
        aliasInPlaceLoop_sound_to_spec hRef fuel (hPres.2.1 hP) (hPres.2.2.2 hCalls) hInit hEv
      obtain ⟨_, stOrig', hOrig, hSt', _, _, _⟩ :=
        aliasInPlaceStep_sound_to_spec (rtEnvSpec_refinesSound hRef) hP hCalls hStep
          ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hMid
      exact ⟨stOrig', hOrig,
        fun id hid => (hEq1 id hid).trans (hSt'.1.init_fixed id hid).2.2,
        hSems1.trans hSt'.2.1, hTr1.trans hSt'.2.2.1, hTok1.trans hSt'.2.2.2⟩

theorem aliasInPlaceLoop_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) :
    ∀ (fuel : Nat) {s : Stmt} {env : Env} {st₀ stOrig' : RuntimeState},
      stmtIsPureSeq s = true →
      EnvInitOk st₀.heap env →
      EvalStmtValid opEnv spec rtEnv env st₀ s (.ok stOrig') →
      ∃ stOpt',
        EvalStmtValid opEnv spec rtEnv env st₀ (aliasInPlaceLoop fuel s) (.ok stOpt') ∧
        (∀ id : AllocId, id.id < st₀.heap.allocs.length → stOpt'.heap.get? id = stOrig'.heap.get? id) ∧
        stOpt'.sems = stOrig'.sems ∧
        stOpt'.trace = stOrig'.trace ∧
        stOpt'.nextTraceToken = stOrig'.nextTraceToken
  | 0, _, _, _, stOrig', _, _, hEv =>
    ⟨stOrig', hEv, fun _ _ => rfl, rfl, rfl, rfl⟩
  | fuel + 1, s, env, st₀, stOrig', hP, hInit, hEv => by
    unfold aliasInPlaceLoop
    cases hStep : aliasInPlaceStep s with
    | none => exact ⟨stOrig', hEv, fun _ _ => rfl, rfl, rfl, rfl⟩
    | some s' =>
      have hPres := aliasInPlaceStep_preserves spec s s' hStep
      obtain ⟨_, stMid', hMid, hSt1, _, _, _⟩ :=
        aliasInPlaceStep_complete hRef hP hStep
          ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hEv
      obtain ⟨stOpt', hOpt, hEq2, hSems2, hTr2, hTok2⟩ :=
        aliasInPlaceLoop_complete hRef fuel (hPres.2.1 hP) hInit hMid
      exact ⟨stOpt', hOpt,
        fun id hid => (hEq2 id hid).trans (hSt1.1.init_fixed id hid).2.2,
        hSems2.trans hSt1.2.1, hTr2.trans hSt1.2.2.1, hTok2.trans hSt1.2.2.2⟩

/-- Top-level soundness of `aliasInPlace`: every terminating execution of `aliasInPlace s` under
    any `rtEnv` satisfying `RefinesSound rtEnv opEnv spec` is simulated by an execution of `s`
    under `rtEnvSpec opEnv` that leaves all initial heap allocations (`id.id < st₀.heap.allocs.length`)
    and non-heap state identical. -/
theorem aliasInPlace_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {s : Stmt} {env : Env} {st₀ stOpt' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hCalls : AllCallsInSpec spec s) (hInit : EnvInitOk st₀.heap env)
    (hEv : EvalStmt rtEnv env st₀ (aliasInPlace s) (.ok stOpt')) :
    ∃ stOrig',
      EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok stOrig') ∧
      (∀ id : AllocId, id.id < st₀.heap.allocs.length → stOpt'.heap.get? id = stOrig'.heap.get? id) ∧
      stOpt'.sems = stOrig'.sems ∧
      stOpt'.trace = stOrig'.trace ∧
      stOpt'.nextTraceToken = stOrig'.nextTraceToken := by
  unfold aliasInPlace at hEv
  simp only [hP, ↓reduceIte] at hEv
  exact aliasInPlaceLoop_sound_to_spec hRef (countAllocates s) hP hCalls hInit hEv

/-- Top-level completeness of `aliasInPlace`: every valid terminating execution of `s` under
    `rtEnv` (satisfying `rtEnv.Refines opEnv spec`) has a matching valid terminating execution of
    `aliasInPlace s` leaving all initial heap allocations and non-heap state identical. -/
theorem aliasInPlace_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {s : Stmt} {env : Env} {st₀ stOrig' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hInit : EnvInitOk st₀.heap env)
    (hEv : EvalStmtValid opEnv spec rtEnv env st₀ s (.ok stOrig')) :
    ∃ stOpt',
      EvalStmtValid opEnv spec rtEnv env st₀ (aliasInPlace s) (.ok stOpt') ∧
      (∀ id : AllocId, id.id < st₀.heap.allocs.length → stOpt'.heap.get? id = stOrig'.heap.get? id) ∧
      stOpt'.sems = stOrig'.sems ∧
      stOpt'.trace = stOrig'.trace ∧
      stOpt'.nextTraceToken = stOrig'.nextTraceToken := by
  unfold aliasInPlace
  simp only [hP, ↓reduceIte]
  exact aliasInPlaceLoop_complete hRef (countAllocates s) hP hInit hEv

/-- Bundled syntactic preservation properties of `aliasInPlace`. -/
theorem aliasInPlace_preserves (spec : PipelineSpec) (s : Stmt) :
    stmtMaxVarId (aliasInPlace s) ≤ stmtMaxVarId s ∧
    (stmtIsPureSeq s = true → stmtIsPureSeq (aliasInPlace s) = true) ∧
    (CopyDstVarsDisjoint s → CopyDstVarsDisjoint (aliasInPlace s)) ∧
    (AllCallsInSpec spec s → AllCallsInSpec spec (aliasInPlace s)) := by
  unfold aliasInPlace
  split
  · exact aliasInPlaceLoop_preserves spec (countAllocates s) s
  · exact ⟨Nat.le_refl _, id, id, id⟩

end Slinky.Builder
