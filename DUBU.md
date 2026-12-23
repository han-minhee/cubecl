# CubeCL for Dubu

The `dubu` branch starts at upstream `94029081763e519933e3bdd20ece18058132e7a0`
with the 16 Dubu commits through `8e358517cad3e462ccfea3ab01385307b23aa98f`.
Keep upstream attribution and Rust library names. The `dubu-cubecl` package
prefix separates these artifacts from upstream. The inspector is local only.

## Prepare a release

1. Merge current upstream main into `dubu`. Review changes to GPU graph capture,
   external streams, host imports, Vulkan dot products, Metal synchronization,
   bind group reuse and AMDGPU lowering. Retain the backend features.
2. Set the workspace version and all exact internal requirements together.
   Never reuse a published version. Update the lockfile and inspect its diff.
3. On a clean commit run `python check-dubu.py` with Python 3.11+ and Cargo
   1.100 or newer. This packages all 22 crates against crates.io in one command,
   checks packaged sources and licenses, and prints dependency order.
   It does not compile or upload the archives. The fork workflow only checks packages.
4. Update Dubu's Git lock and exact version together. Compare the source tree
   and extracted archive graphs using the Dubu release guide. Measure every
   backend on suitable hardware before claiming optimization parity.

## After approval

Confirm package availability, ownership, account limits and token scopes.
Use `python check-dubu.py --order-only` for dependency order. For each package
verify its dry run, release that exact version, then wait for the index to
expose it before dependents. Stop on any mismatch. Compare downloaded source
and feature selections with the approved artifacts before releasing Dubu.
Keep the normal `cubecl-hip-sys` dependency. It is a separate system binding.
