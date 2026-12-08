"""Tango device using BlobNet to find atomic columns in DATA/Tiled images.

BlobNet was trained on columns 11-15 px apart and returns roughly that spacing
whatever it is given, so the image handed to it has to be sampled in that range.
See docs/MCP/blobnet.md.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import tango
from scipy import ndimage
from tango import AttrWriteType, DevState
from tango.server import Device, attribute, command, device_property
from tiled.client import from_uri

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR: ImportError | None = exc
else:
    _TORCH_IMPORT_ERROR = None

# BlobNet's own peak-finder defaults. They suit the scale it was trained at:
# blobs 1.4-3 px wide stamped with target_sigma 2, so 3 px is about one blob
# width apart and the 5 px window covers one without reaching its neighbour.
PEAK_MIN_DISTANCE_PX = 3
PEAK_WINDOW_PX = 5


def _read_first_array(node: Any) -> np.ndarray:
    """Read the first array below a Tiled node in deterministic key order."""
    read = getattr(node, "read", None)
    if callable(read):
        return np.asarray(read())

    keys = getattr(node, "keys", None)
    if callable(keys):
        for child_name in sorted(str(name) for name in keys()):
            try:
                return _read_first_array(node[child_name])
            except ValueError:
                continue

    raise ValueError("The DATA/Tiled key does not contain a readable array")


def _pixel_nm_from_metadata(node: Any) -> float:
    """Pixel size in nanometres from a Tiled node's metadata, or 0 if absent."""
    metadata = dict(getattr(node, "metadata", {}) or {})
    for key in ("pixel_size_nm", "pixel_nm"):
        if metadata.get(key):
            return float(metadata[key])
    for key, factor in (("pixel_size_m", 1e9), ("pixel_size", 1e9),
                        ("pixel_size_angstrom", 0.1)):
        if metadata.get(key):
            return float(metadata[key]) * factor
    return 0.0


def _prepare_image(image: np.ndarray) -> np.ndarray:
    """Normalize and flatten an image the way BlobNet was trained on.

    A light blur minus a heavy one drops thickness and illumination gradients and
    keeps column-sized features.
    """
    gray = np.squeeze(np.asarray(image)).astype(np.float32)
    if gray.ndim == 3:
        gray = gray[..., 0]
    if gray.ndim != 2:
        raise ValueError(
            f"BlobNet requires a 2-D image; received shape {np.shape(image)}")
    if not np.any(np.isfinite(gray)):
        raise ValueError("Image contains no finite values")

    def stretch(array: np.ndarray) -> np.ndarray:
        low, high = np.percentile(array[np.isfinite(array)], [1.0, 99.8])
        return np.clip((array - low) / max(high - low, 1e-8), 0, 1).astype(np.float32)

    flat = stretch(gray)
    return stretch(ndimage.gaussian_filter(flat, 1) - ndimage.gaussian_filter(flat, 10))


def _tile_corners(height: int, width: int, tile: int = 512,
                  overlap: int = 64) -> list[tuple[int, int]]:
    """Top-left corner of every tile needed to cover an image."""
    step = tile - overlap
    return [(min(y, height - tile), min(x, width - tile))
            for y in range(0, max(1, height - overlap), step)
            for x in range(0, max(1, width - overlap), step)]


class BLOBNET(Device):
    """Find atomic columns in DATA/Tiled image keys and save their positions."""

    blobnet_root = device_property(
        dtype=str,
        default_value="",
        doc="Folder holding the BlobNet clone (contains blobnet/ and artifacts/)",
    )
    model_name = device_property(
        dtype=str,
        default_value="random",
        doc="Trained network under artifacts/manuscript_models: random, hexagonal, square",
    )
    data_device_address = device_property(
        dtype=str,
        default_value="asyncroscopy/data/default",
        doc="Tango DATA device used to read input keys and save column positions",
    )
    compute_device = device_property(
        dtype=str,
        default_value="cuda",
        doc="PyTorch compute device: 'auto', 'cpu', 'cuda', or a CUDA index such as 'cuda:1'",
    )

    threshold_rel = attribute(
        dtype=float,
        access=AttrWriteType.READ_WRITE,
        doc="How bright a spot must be to count as a column, as a fraction of the "
            "brightest point in the heat map. Lower finds more, including more "
            "false ones. Default 0.5.",
    )
    pixel_nm = attribute(
        dtype=float,
        access=AttrWriteType.READ_WRITE,
        doc="Nanometres per pixel, recorded alongside the positions. 0 means take "
            "it from the Tiled key's metadata if that carries one.",
    )
    n_columns = attribute(
        dtype=int,
        access=AttrWriteType.READ,
        doc="How many atomic columns the last find_columns call located.",
    )
    positions = attribute(
        dtype=str,
        access=AttrWriteType.READ,
        doc="Every column position from the last call, as JSON [[row, column], ...] "
            "in pixels.",
    )

    def init_device(self) -> None:
        """Load BlobNet onto the requested compute device."""
        Device.init_device(self)
        self.set_state(DevState.INIT)
        self._threshold_rel = 0.5
        self._pixel_nm = 0.0
        self._n_columns = 0
        self._positions: list[list[float]] = []
        self._data_proxy = None
        self._model = None
        self._find_peaks = None
        self._active_compute_device = "unavailable"

        if _TORCH_IMPORT_ERROR is not None:
            message = (
                "PyTorch is not installed. Run `uv pip install torch torchvision` "
                "before starting this server; on an sm_120 card add "
                "`--index-url https://download.pytorch.org/whl/cu128`. "
                f"Import error: {_TORCH_IMPORT_ERROR}"
            )
            self.set_state(DevState.FAULT)
            self.set_status(message)
            self.error_stream(message)
            return

        try:
            assert torch is not None
            root = Path(self.blobnet_root).expanduser()
            if not (root / "blobnet" / "networks.py").is_file():
                raise FileNotFoundError(
                    f"blobnet_root {str(root)!r} does not contain blobnet/networks.py. "
                    "Clone https://github.com/AustinHouston/BlobNet and point the "
                    "property at it."
                )

            requested = self.compute_device.strip().lower()
            if requested == "auto":
                requested = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(requested)
            if device.type not in {"cpu", "cuda"}:
                raise ValueError(
                    f"Unsupported compute_device {self.compute_device!r}; "
                    "expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'"
                )
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    f"compute_device is {self.compute_device!r}, but CUDA is unavailable "
                    f"in PyTorch {torch.__version__}. Install a CUDA-enabled build."
                )
            if device.type == "cuda":
                # A wheel only carries kernels for the architectures it was built
                # for. sm_120 needs CUDA 12.8+; an older one fails at the first conv.
                major, minor = torch.cuda.get_device_capability(device)
                architecture = f"sm_{major}{minor}"
                if architecture not in torch.cuda.get_arch_list():
                    raise RuntimeError(
                        f"{torch.cuda.get_device_name(device)} is {architecture}, but "
                        f"PyTorch {torch.__version__} was built only for "
                        f"{torch.cuda.get_arch_list()}. Install a PyTorch built for "
                        "CUDA 12.8 or newer."
                    )

            self._active_compute_device = str(device)
            self._load_model(root, device)
            self.set_state(DevState.ON)
            message = (f"BlobNet {self.model_name!r} initialized on "
                       f"{self._active_compute_device}")
            self.set_status(message)
            self.info_stream(message)
        except Exception as exc:
            self.set_state(DevState.FAULT)
            self.set_status(f"Initialization failed: {exc}")
            self.error_stream(f"Initialization failed: {exc}")

    def _load_model(self, root: Path, device: Any) -> None:
        """Import the BlobNet modules from the clone and load the checkpoint."""
        assert torch is not None

        def from_clone(name: str):
            spec = importlib.util.spec_from_file_location(
                f"_blobnet_{name}", root / "blobnet" / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module

        checkpoint = root / "artifacts" / "manuscript_models" / self.model_name / "unet_best.pth"
        if not checkpoint.exists():
            available = sorted(p.name for p in checkpoint.parent.parent.glob("*")) \
                if checkpoint.parent.parent.is_dir() else []
            raise FileNotFoundError(
                f"No trained network {self.model_name!r} under {root}. "
                f"Available: {available or 'none'}"
            )

        self._find_peaks = from_clone("metrics").extract_subpixel_peak_positions
        model = from_clone("networks").build_unet(
            num_filters=[32, 64, 128, 256], dropout=0.2)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved.get("model_state_dict", saved))
        self._model = model.to(device).eval()

    def _get_data_proxy(self):
        """Return the configured DATA proxy, retrying startup-time failures."""
        if self._data_proxy is None:
            if not self.data_device_address:
                raise RuntimeError("No DATA device is configured for BlobNet")
            self._data_proxy = tango.DeviceProxy(self.data_device_address)
            self._data_proxy.set_timeout_millis(120_000)
        return self._data_proxy

    def _tiled_uri(self, data_proxy: Any) -> str:
        """The Tiled URI the DATA device is serving."""
        uri = json.loads(data_proxy.get_config()).get("uri")
        if not uri:
            raise RuntimeError(
                f"DATA device {self.data_device_address!r} did not provide a Tiled URI")
        return uri

    def _load_image_from_key(self, key: str, uri: str) -> tuple[np.ndarray, Any]:
        """Resolve a DATA/Tiled key and read its first array dataset."""
        client = from_uri(uri)
        try:
            node = client[key]
        except KeyError as exc:
            raise FileNotFoundError(
                f"Could not resolve data key {key!r} from Tiled server {uri!r}"
            ) from exc
        return _read_first_array(node), node

    def heat_map(self, image: np.ndarray, tile: int = 512, overlap: int = 64) -> np.ndarray:
        """Run BlobNet over a prepared image, tiling with a faded overlap."""
        if self._model is None:
            raise RuntimeError("BlobNet model is not initialized")
        assert torch is not None

        def network(patch: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                tensor = torch.from_numpy(np.ascontiguousarray(patch))[None, None]
                tensor = tensor.to(self._active_compute_device)
                return torch.sigmoid(self._model(tensor))[0, 0].float().cpu().numpy()

        height, width = image.shape
        if min(height, width) < 8:
            raise ValueError(
                f"Image {height}x{width} is too small for BlobNet; both sides "
                "must be at least 8 px")

        if max(height, width) <= tile:
            # The network needs both sides divisible by 8; this trims at most 7 px.
            trimmed_h, trimmed_w = height - height % 8, width - width % 8
            out = np.zeros_like(image)
            out[:trimmed_h, :trimmed_w] = network(image[:trimmed_h, :trimmed_w])
            return out

        # A tile cannot be larger than either side of the image, or the corners
        # run off the edge and the network is handed mismatched patches. Keep it
        # a multiple of 8, and keep the step positive on a narrow image.
        tile = min(tile, height, width)
        tile -= tile % 8
        overlap = min(overlap, tile // 2)

        total = np.zeros((height, width), np.float32)
        weight = np.zeros((height, width), np.float32)
        # Trimmed Hanning: the untrimmed window is zero at both ends, which
        # leaves the image's first and last row with no weight at all.
        taper = np.hanning(tile + 2)[1:-1]
        fade = taper[:, None] * taper[None, :]
        for y0, x0 in _tile_corners(height, width, tile, overlap):
            total[y0:y0 + tile, x0:x0 + tile] += network(
                image[y0:y0 + tile, x0:x0 + tile]) * fade
            weight[y0:y0 + tile, x0:x0 + tile] += fade
        return total / np.maximum(weight, 1e-8)

    def read_threshold_rel(self) -> float:
        return self._threshold_rel

    def write_threshold_rel(self, value: float) -> None:
        self._threshold_rel = value

    def read_pixel_nm(self) -> float:
        return self._pixel_nm

    def write_pixel_nm(self, value: float) -> None:
        self._pixel_nm = value

    def read_n_columns(self) -> int:
        return self._n_columns

    def read_positions(self) -> str:
        return json.dumps(self._positions)

    @attribute(dtype=str, doc="Which processor or graphics card BlobNet is running on, "
                              "as JSON. Read this to confirm the GPU is in use.")
    def compute_device_in_use(self) -> str:
        """Return the active device, so a client can confirm the GPU is being used."""
        info: dict[str, Any] = {"device": self._active_compute_device}
        if torch is not None and self._active_compute_device.startswith("cuda"):
            device = torch.device(self._active_compute_device)
            info.update(name=torch.cuda.get_device_name(device),
                        torch_version=torch.__version__)
        return json.dumps(info)

    # doc_in and doc_out are what an MCP client is shown, so the sampling
    # requirement has to live here: the Python docstring below never reaches it.
    @command(
        dtype_in=str,
        doc_in="A DATA/Tiled image key, not a file path. BlobNet only resolves "
               "columns 11-15 px apart, so the image must be acquired at a "
               "magnification where the atomic spacing falls in that range: "
               "multiply the pixel size in nm by 13 and it should land near the "
               "real spacing, about 0.2 nm for most materials. Outside that range "
               "it still returns a plausible number of columns, and they are noise.",
        dtype_out=str,
        doc_out="The key of a new (N, 2) array of row and column in pixels, with "
                "per-column confidences, the pixel size and the model on its "
                "metadata.",
    )
    def find_columns(self, data_key: str) -> str:
        """Locate atomic columns in a DATA/Tiled image and save their positions.

        Takes a stored image key, not a path. Returns the key of a new (N, 2) array
        of row and column in pixels, with confidences on its metadata.
        """
        try:
            data_proxy = self._get_data_proxy()
            uri = self._tiled_uri(data_proxy)
            image_data, node = self._load_image_from_key(data_key, uri)

            heat = self.heat_map(_prepare_image(image_data))
            assert self._find_peaks is not None
            yx = np.asarray(self._find_peaks(
                heat, threshold_rel=self._threshold_rel,
                min_distance=PEAK_MIN_DISTANCE_PX,
                window_size=PEAK_WINDOW_PX), float)
            if yx.size == 0:
                raise ValueError("No columns found. Lower threshold_rel.")

            rows = np.clip(np.rint(yx[:, 0]).astype(int), 0, heat.shape[0] - 1)
            cols = np.clip(np.rint(yx[:, 1]).astype(int), 0, heat.shape[1] - 1)
            confidence = heat[rows, cols]

            self._n_columns = int(len(yx))
            self._positions = [[float(r), float(c)] for r, c in yx]

            metadata = {
                "acquisition_type": "atomic_columns",
                "detector": "blobnet",
                "source_data_key": data_key,
                "model": self.model_name,
                "compute_device": self._active_compute_device,
                "n_columns": self._n_columns,
                "threshold_rel": self._threshold_rel,
                "pixel_nm": self._pixel_nm or _pixel_nm_from_metadata(node),
                "confidence": [float(v) for v in confidence],
            }

            key = f"columns_{uuid4().hex}"
            tiled = from_uri(
                uri, api_key=os.environ.get("ASYNCROSCOPY_TILED_API_KEY", "secret"))
            tiled.write_array(yx, key=key, metadata=metadata)
            return key
        except Exception as exc:
            message = f"Failed to find columns in DATA key {data_key!r}: {exc}"
            self.error_stream(message)
            raise RuntimeError(message) from exc

    @command(
        dtype_in=int,
        doc_in="A one-based column number from the last find_columns call.",
        dtype_out=str,
        doc_out="That column's [row, column] in pixels, as JSON.",
    )
    def get_position(self, column_id: int) -> str:
        """One column's position from the last find_columns call, counting from 1."""
        if column_id < 1 or column_id > len(self._positions):
            raise ValueError(f"Column ID {column_id} does not exist")
        return json.dumps(self._positions[column_id - 1])


if __name__ == "__main__":
    BLOBNET.run_server()
