/-
Programmatic axiom audit for the `Slinky` library.

Loads the compiled `Slinky` environment and inspects EVERY declaration in every
`Slinky` / `Slinky.*` module:
1. Fails if any custom `axiom` declaration exists in `Slinky` / `Slinky.*`.
2. Collects all transitive axioms for every theorem and definition in `Slinky` / `Slinky.*`
   and fails if any axiom outside `{propext, Classical.choice, Quot.sound}` is used
   (catching `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, etc.).

Run from `proofs/` after `lake build`:
  lake env lean --run scripts/check_axioms.lean
-/

import Lean
import Lean.Util.CollectAxioms

open Lean

private def allowedAxioms : Array Name :=
  #[``propext, ``Classical.choice, ``Quot.sound]

private def isSlinkyModule (modName : Name) : Bool :=
  modName == `Slinky || (`Slinky).isPrefixOf modName

private abbrev ReadEnvM := ReaderT Environment Id

private instance : MonadEnv ReadEnvM where
  getEnv := read
  modifyEnv _ := pure ()

private def getAxiomsOf (env : Environment) (name : Name) : Array Name :=
  (Lean.collectAxioms (m := ReadEnvM) name).run env

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Slinky, importAll := true }] {} (loadExts := false)
  let mut checked : Nat := 0
  let mut failures : Array String := #[]
  for (name, cinfo) in env.constants.map₁ do
    let some modIdx := env.getModuleIdxFor? name | continue
    let modName := env.header.moduleNames[modIdx.toNat]!
    if !isSlinkyModule modName then continue
    match cinfo with
    | .axiomInfo _ =>
      failures := failures.push s!"custom axiom declared in {modName}: {name}"
    | .thmInfo _ | .defnInfo _ =>
      checked := checked + 1
      let axioms := getAxiomsOf env name
      let bad := axioms.filter fun ax => !allowedAxioms.contains ax
      if !bad.isEmpty then
        failures := failures.push s!"{name} ({modName}) uses disallowed axioms: {bad.toList}"
    | _ => pure ()
  if checked == 0 then
    IO.eprintln "[FAIL] Axiom audit found 0 declarations in Slinky.* (is Slinky built?)"
    return 1
  if !failures.isEmpty then
    IO.eprintln s!"[FAIL] Axiom audit found {failures.size} violation(s):"
    for msg in failures do
      IO.eprintln s!"  - {msg}"
    return 1
  IO.println s!"[PASS] Audited {checked} Slinky declarations: all use only standard axioms ({allowedAxioms.toList})."
  return 0
