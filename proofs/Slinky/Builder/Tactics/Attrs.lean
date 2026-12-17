/-
Custom `@[simp]` attribute sets and `aesop` rule sets for `Slinky.Builder` proofs.

Declared in a standalone module because Lean requires `register_simp_attr` and
`declare_aesop_rule_sets` to be imported before they are used.
-/

module

public meta import Lean.Meta.Tactic.Simp.RegisterCommand
public meta import Aesop.Frontend
meta import Aesop.Frontend.Basic

public meta section

/-- Rewrite rules for environment/heap framing (`Env.set`, `Heap.SameOutside`, `readBuf`). -/
register_simp_attr slinky_frame

/-- Rewrite rules for expression/box safety, freshness, and scope/ancestor properties. -/
register_simp_attr slinky_safe

/-- Rewrite rules for domain integer/interval arithmetic and coordinate canonicalization. -/
register_simp_attr slinky_arith

/-- Rewrite rules for monadic `Except`/`Option` and expression-evaluation inversion. -/
register_simp_attr slinky_inv

end

-- Aesop rule sets for routine side conditions in `Slinky.Builder`.
declare_aesop_rule_sets [SlinkySafe, SlinkyFrame]
