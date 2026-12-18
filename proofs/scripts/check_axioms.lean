/-
Programmatic axiom audit for the `Slinky` library.

Loads the compiled `Slinky` environment and inspects EVERY declaration in every
`Slinky` / `Slinky.*` module:
1. Fails if any custom `axiom` declaration exists in `Slinky` / `Slinky.*`.
2. Runs an O(V + E) exact union-reachability DFS over all theorems, definitions,
   and opaque constants in `Slinky` / `Slinky.*` (with a shared `visited` set,
   exact even in the presence of mutual recursion cycles) and fails if any axiom
   outside `{propext, Classical.choice, Quot.sound}` is reachable (catching
   `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, etc.).
3. If any disallowed axiom is reachable, falls back to per-declaration axiom
   collection to pinpoint every offending declaration.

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

private structure ReachState where
  visited : NameSet := {}
  axioms  : NameSet := {}

private abbrev ReachM := ReaderT Environment (StateM ReachState)

/-- Exact O(V + E) reachability DFS mirroring `Lean.Util.CollectAxioms`. -/
private partial def collectReachable (c : Name) : ReachM Unit := do
  if (← get).visited.contains c then return
  modify fun s => { s with visited := s.visited.insert c }
  let collectExpr (e : Expr) : ReachM Unit := e.getUsedConstants.forM collectReachable
  let env ← read
  match env.checked.get.find? c with
  | some (.axiomInfo v)  =>
    modify fun s => { s with axioms := s.axioms.insert c }
    collectExpr v.type
  | some (.defnInfo v)   => collectExpr v.type *> collectExpr v.value
  | some (.thmInfo v)    => collectExpr v.type *> collectExpr v.value
  | some (.opaqueInfo v) => collectExpr v.type *> collectExpr v.value
  | some (.quotInfo _)   => pure ()
  | some (.ctorInfo v)   => collectExpr v.type
  | some (.recInfo v)    => collectExpr v.type
  | some (.inductInfo v) => collectExpr v.type *> v.ctors.forM collectReachable
  | none                 => pure ()

private def getAxiomsOf (privEnv : Environment) (name : Name) : Array Name :=
  let (_, st) := ((collectReachable name).run privEnv).run {}
  st.axioms.toArray.qsort Name.lt

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Slinky, importAll := true }] {} (loadExts := false)
  let privEnv := env.setExporting false
  let mut targets : Array (Name × Name) := #[]
  let mut failures : Array String := #[]
  let mut st : ReachState := {}
  for (name, cinfo) in env.constants.map₁ do
    let some modIdx := env.getModuleIdxFor? name | continue
    let modName := env.header.moduleNames[modIdx.toNat]!
    if !isSlinkyModule modName then continue
    match cinfo with
    | .axiomInfo _ =>
      failures := failures.push s!"custom axiom declared in {modName}: {name}"
    | .thmInfo _ | .defnInfo _ | .opaqueInfo _ =>
      targets := targets.push (name, modName)
      let (_, st') := ((collectReachable name).run privEnv).run st
      st := st'
    | _ => pure ()
  let requiredTheorems : Array Name := #[
    `Slinky.Builder.buildPipeline_sound,
    `Slinky.Builder.buildPipeline_complete,
    `Slinky.Builder.buildPipeline_concSound,
    `Slinky.Builder.buildPipelineNoChecks_complete,
    `Slinky.Builder.buildPipelineNoChecks_sound_of_sufficient
  ]
  for req in requiredTheorems do
    if !env.contains req then
      failures := failures.push s!"missing required top-level theorem: {req}"
  if targets.isEmpty then
    IO.eprintln "[FAIL] Axiom audit found 0 declarations in Slinky.* (is Slinky built?)"
    return 1
  let badUnion := st.axioms.toArray.filter fun ax => !allowedAxioms.contains ax
  if !badUnion.isEmpty then
    for (name, modName) in targets do
      let axs := getAxiomsOf privEnv name
      let bad := axs.filter fun ax => !allowedAxioms.contains ax
      if !bad.isEmpty then
        failures := failures.push s!"{name} ({modName}) uses disallowed axioms: {bad.toList}"
  if !failures.isEmpty then
    IO.eprintln s!"[FAIL] Axiom audit found {failures.size} violation(s):"
    for msg in failures do
      IO.eprintln s!"  - {msg}"
    return 1
  IO.println s!"[PASS] Audited {targets.size} Slinky declarations (visited {st.visited.size} constants): all use only standard axioms ({allowedAxioms.toList})."
  return 0
