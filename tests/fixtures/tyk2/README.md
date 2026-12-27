# TYK2 property reference

The three 3D records come from [cuFEP's TYK2 example](https://github.com/ytworks/cuFEP/blob/d2fe912b2a01f69135640e07753b3e1c7ebd88b8/examples/rbfe_tyk2/ligands.sdf).
They derive from the [Schrödinger public binding free energy benchmark](https://github.com/schrodinger/public_binding_free_energy_benchmark),
copyright 2023 Gregory A. Ross, under the [MIT license](LICENSE).
The only edit removes one trailing space from each of the three SDF property headers.

| File | SHA-256 |
|---|---|
| Original SDF | `94a5547f3809a81b37cb95837a84e34991d8900ac43c4885429caf3905eae268` |
| Local SDF | `ab36ff888a4d0fcdc2727356e7d7daf89fecfb10d6781261239a5faf4f3799d4` |
| [Original license](https://github.com/ytworks/cuFEP/blob/d2fe912b2a01f69135640e07753b3e1c7ebd88b8/benchmarks/THIRD_PARTY/schrodinger_public_binding_free_energy_benchmark_LICENSE) | `5711cdb7ab7a4b3889514af93f16bd81ba61519e0eb2cc7c94813c6bb40bd0cf` |

Use `ejm_31` as the single seed and inject `ejm_46` and `ejm_49` as proposals in tests.
Remove experimental properties before sending records to an engine. In particular,
cuFEP reads the `r_exp_dg` tag automatically. These tests check molecular properties only.
