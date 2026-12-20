# Package manifest

This package includes:

- New revision pipeline and experiment scripts under `src/` and `scripts/`.
- Sequential shell launchers under `shell/`.
- Editable path/experiment configuration under `config/`.
- CIFAR-10N manifest template under `templates/`.
- Immutable snapshots of Python source files uploaded in this conversation under `legacy/`.

This package intentionally does not include the private server dataset, trained model checkpoints, full feature caches, or the contents of the server-only `ADDFL_Phase1_Addons` folder. Configure paths to those assets on the user's server. Old experiment outputs are not copied or modified.
