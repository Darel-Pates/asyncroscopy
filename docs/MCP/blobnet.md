# BlobNet Atomic Columns

`asyncroscopy.mcp.blobnet.BLOBNET` finds atomic columns in DATA/Tiled image keys
and writes their positions back as a new key. It needs no launcher of its own:
`run_servers.py` starts any device given a `module_name`, a `class_name` and a
`properties` block, so BLOBNET is one entry in
[configs/BlobNet.yaml](../../configs/BlobNet.yaml).

It is a Tango device, so MCP picks it up with no MCP-side change: the server
discovers `BLOBNET.find_columns` and `BLOBNET.get_position` from the Tango
database like any other device command.

## Start It

```bash
uv sync --extra blobnet
uv run startup_scripts/run_servers.py --yaml configs/BlobNet.yaml
```

That config is the digital twin plus BLOBNET, so it needs no microscope. It
brings up the Tango database, DATA, a Tiled server and the device together, and
registers `asyncroscopy/blobnet/default`. To run against the microscope
instead, copy the `blobnet` entry into `Spectra300.yaml`.

Point `blobnet_root` at your BlobNet clone. `compute_device` is `cuda` so that a
missing GPU gives `FAULT` rather than silently falling back; set it to `cpu` to
run without one.

## Commands

| command | in | out |
|---|---|---|
| `find_columns` | DATA key of an image | DATA key of an (N, 2) position array |
| `get_position` | one-based column ID | `[row, col]` as JSON |

The output key holds row/column positions in pixels. Its metadata carries the
per-column confidences, the pixel size, the model and the compute device used.

## Attributes

| attribute | | |
|---|---|---|
| `threshold_rel` | RW | peak cut-off as a fraction of the heat-map maximum (0.5) |
| `pixel_nm` | RW | pixel size recorded with the positions; 0 means take it from the Tiled key (0) |
| `n_columns` | R | columns found by the last call |
| `positions` | R | those positions as JSON |
| `compute_device_in_use` | R | the processor or card in use |

## Sampling

BlobNet was trained on columns 11-15 px apart and returns roughly that spacing
whatever it is given. The device does not measure or correct the sampling, so
an image outside that range will still produce detections and they will not
mean anything. Choose a magnification that puts the columns in that range, or
crop and rescale before registering the image.

## GPU

`compute_device` defaults to `cuda`, not `auto`, so a missing GPU puts the
device in `FAULT` rather than quietly running on the processor.

The device also checks that this PyTorch build has kernels for this card. An
RTX 5090 is `sm_120` and needs a CUDA 12.8+ build; an older wheel imports fine
and then fails at the first convolution with `no kernel image is available for
execution on the device`. That is caught at `init_device` instead:

```
Initialization failed: NVIDIA GeForce RTX 5090 is sm_120, but PyTorch 2.6.0+cu124
was built only for ['sm_70', ... 'sm_90']. Detection would fail with 'no kernel
image is available for execution on the device'. Install a PyTorch built for
CUDA 12.8 or newer.
```

Read `compute_device_in_use` to confirm the card in use at any time.

## Test Changes

```bash
uv run pytest tests/test_blobnet.py
```
