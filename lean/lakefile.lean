import Lake
open Lake DSL

package SOSpGWWExactGap where
  moreLeanArgs := #["-DwarningAsError=true"]

@[default_target]
lean_lib SOSpGWWExactGap where
  roots := #[`SOSpGWWExactGap]
