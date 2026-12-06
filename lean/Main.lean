import AtomsLean

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--version"] =>
    IO.println s!"atoms-oracle {AtomsLean.Oracle.oracleVersion}"
    return 0
  | [] =>
    let stdin ← IO.getStdin
    -- Guard TTY stdin so subprocess calls without `input=` (e.g. `oracle_ping()`) never hang waiting for EOF.
    let raw ← if (← stdin.isTty) then pure "" else stdin.readToEnd
    let (ok, out) := AtomsLean.Oracle.runOracleJson raw
    IO.println out
    return if ok then 0 else 1
  | _ =>
    IO.println (AtomsLean.Oracle.errorJson "usage: atoms-oracle [--version]").compress
    return 1
