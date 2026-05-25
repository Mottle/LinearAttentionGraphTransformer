# GPS — Agent Guidelines

## Setup & Run

```bash
pixi install               # install env (all deps in pixi.toml, never pip)
pixi run python main.py --cfg configs/GPS/zinc-GPS+RWSE.yaml wandb.use=False
pixi run python main.py --cfg configs/GPS/zinc-GPS+RWSE.yaml --repeat 5 wandb.use=False
```

## Tests

```bash
pixi run python -m unittest discover -s unittests   # all 19 tests
pixi run python -m unittest unittests.test_eigvecs   # single file
pixi run python -m unittest unittests.test_eigvecs.TestEigvecsNormalization.test_L1
```

## Code Quality

```bash
pixi run black .           # formatter (88 char line length)
```

## Architecture

- **Package**: `gps/` (imported as `import gps` in `main.py:6` for auto-registration)
- **Auto-registration**: `gps/*/__init__.py` auto-discovers `.py` files via glob; `gps/__init__.py` does `from .subpkg import *`
- **Registration decorators**: `@register_network("Name")` in `gps/network/`, `@register_node_encoder("Name")` in `gps/encoder/`, `@register_head("Name")` in `gps/head/`
- **Config**: YACS system — YAML configs under `configs/`, default values set via `@register_config("name")` in `gps/config/*.py`
- **Entry point**: `main.py` → `gps/__init__.py` (registers custom modules) → `torch_geometric.graphgym` pipeline

### Model selection

`model.type` in YAML selects the registered network (e.g. `GPSModel`, `LinearGraphTransformer`). `gnn.head` selects the prediction head.

### Key config wiring

`cfg.gt.dim_hidden` **must** equal `cfg.gnn.dim_inner` (enforced by `GPSModel.__init__`).

## LGT (Linear Graph Transformer) models

Custom linear-attention-based model with dependency `flash-linear-attention` in `pixi.toml`. Naming: `LGT_<AttentionName>`. Structure:

```
gps/encoder/linear_graph_transformer_pe_encoder.py  — LinearGraphTransformerPEEncoder (linear PE projector)
gps/layer/linear_graph_transformer_layer.py         — LinearGraphTransformerLayer (dual GDN + FFN, Pre-Norm)
gps/network/linear_graph_transformer.py             — LinearGraphTransformer (@register_network)
```

Config examples: `configs/GPS/zinc-LGT+RWSE.yaml`, `configs/GPS/nci1-LGT.yaml`, `configs/GPS/nci1-LGT-sum.yaml`.

Key `cfg.gt.*` params: `pe_dim_x/rwse/lap/deg`, `gdn_short_conv`, `gdn_head_dim`, `gdn_expand_v`, `dual_fla`, `gdn_fusion`, `perm_ensemble`, `perm_pct`, `perm_lambda`.

## Notes

- Only `pixi` for deps — pip installs will not work (system site-packages read-only)
- Tests download datasets on first run (NCI1 for test_eigvecs)
- Python 3.13, CUDA 12.9
