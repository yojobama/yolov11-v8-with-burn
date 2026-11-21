# Patches that were tried and are not applied

`register-prefetch-and-align-hint.patch` (round 30): `git apply` on the tree at commit c1a0d40.
- **Register prefetch** (`CUBEK_REG_PREFETCH=1|2`): `LoadingJob::{fetch_task, store_task, supports_prefetch}`, a
  software-pipelined loop in cubek-matmul's simple matmul (next tile's global reads issued into registers before the
  current tile's math, written to shared memory after the next barrier), fallbacks for the other loaders.
  Mode 2 uses an unconditional unchecked read (valid only without padding or ragged edges).
- **Alignment hint** (`memory::ATTR_KEY_ALIGN_HINT`): the unroller tags the first piece of a split vector load or
  store with the whole vector's alignment; the SPIR-V lowering uses it.
- Also an fp8-output accumulator fix (`MatmulElems::from_globals`) and the `cubecl-std` patch line (that crate is not
  vendored in the tree; vendor it again before applying).
Results: README round 30. Neither was faster.
