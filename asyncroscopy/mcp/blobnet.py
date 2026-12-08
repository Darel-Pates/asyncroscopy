"""Tango device using BlobNet to find atomic columns in DATA/Tiled acquisitions."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

import numpy as np
import tango
from scipy import ndimage
from scipy.spatial import cKDTree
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

# BlobNet was trained on images whose columns sit this many pixels apart. It
# returns roughly that spacing whatever it is given, so an image sampled well
# outside the band describes the training set rather than the specimen.
BAND_PX = (11.0, 15.0)
TARGET_PX = 13.0


class ScaleReport(TypedDict):
    """What the diffractogram says about the sampling of one image."""

    resolved: bool
    spacing_nm: float | None
    spacing_px: float | None
    in_band: bool
    resample: float | None
    chosen_by: str
    rings_nm: list[float]
    independent_nm: list[float]
    ambiguous: bool
    warning: str


def _read_first_array(node: Any) -> np.ndarray:
    """Read the first array below a Tiled node in deterministic key order."""
    read = getattr(node, "read", None)
    if callable(read):
        return np.asarray(read())

    keys = getattr(node, "keys", None)
    if callable(keys):
        child_names = sorted(str(name) for name in keys())
        for child_name in child_names:
            try:
                return _read_first_array(node[child_name])
            except ValueError:
                continue

    raise ValueError("The DATA/Tiled key does not contain a readable array")


def _pixel_nm_from_metadata(node: Any) -> float | None:
    """Pixel size in nanometres from a Tiled node's metadata, if it records one."""
    metadata = dict(getattr(node, "metadata", {}) or {})
    for key in ("pixel_size_nm", "pixel_nm"):
        if metadata.get(key):
            return float(metadata[key])
    for key, factor in (("pixel_size_m", 1e9), ("pixel_size", 1e9),
                        ("pixel_size_angstrom", 0.1)):
        if metadata.get(key):
            return float(metadata[key]) * factor
    return None


def _combine_frames(stack: np.ndarray) -> tuple[np.ndarray, int]:
    """Align a frame series onto its first frame and add it up.

    A series is several exposures of one field. Adding them is worth up to the
    full frame count in signal, but drift during acquisition smears the sum, so
    each frame is phase-correlated against the first and shifted back. Returns
    the sum and the largest shift applied.
    """
    first = np.asarray(stack[..., 0], np.float32)
    if stack.shape[-1] == 1:
        return first, 0

    reference_fft = np.fft.fft2(first)
    total = first.copy()
    worst = 0
    for index in range(1, stack.shape[-1]):
        frame = np.asarray(stack[..., index], np.float32)
        product = reference_fft * np.conj(np.fft.fft2(frame))
        peak = np.abs(np.fft.ifft2(product / np.maximum(np.abs(product), 1e-12)))
        dy, dx = np.unravel_index(np.argmax(peak), peak.shape)
        height, width = frame.shape
        dy = int(dy - height * (dy > height // 2))
        dx = int(dx - width * (dx > width // 2))
        total += np.roll(frame, (dy, dx), axis=(0, 1))
        worst = max(worst, abs(dy), abs(dx))
    return total, worst


def _prepare_image(image: np.ndarray) -> np.ndarray:
    """Normalize a 2-D image and remove its slow background for BlobNet.

    Subtracting a heavily blurred copy from a lightly blurred one takes out
    gradual thickness and illumination changes while keeping features the size
    of an atomic column. This is what BlobNet was trained on. It changes what
    the network is shown, never what is measured.
    """
    gray = np.squeeze(np.asarray(image)).astype(np.float32)
    if gray.ndim == 3:
        gray, _ = _combine_frames(gray)
    if gray.ndim != 2:
        raise ValueError(
            f"BlobNet requires a 2-D image; received shape {np.shape(image)}"
        )

    finite = np.isfinite(gray)
    if not np.any(finite):
        raise ValueError("Image contains no finite values")

    def stretch(array: np.ndarray) -> np.ndarray:
        low, high = np.percentile(array[np.isfinite(array)], [1.0, 99.8])
        return np.clip((array - low) / max(high - low, 1e-8), 0, 1).astype(np.float32)

    flat = stretch(gray)
    return stretch(ndimage.gaussian_filter(flat, 1) - ndimage.gaussian_filter(flat, 10))


def _measure_scale(image: np.ndarray, pixel_nm: float,
                   spacing_nm: float | None = None) -> ScaleReport:
    """Find the column spacing from the diffractogram and judge the sampling."""
    array = np.asarray(np.squeeze(image), np.float32)
    size = min(array.shape)
    array = array[:size, :size]
    array = (array - array.mean()) / (array.std() + 1e-12)
    window = np.outer(np.hanning(size), np.hanning(size))
    power = np.abs(np.fft.fftshift(np.fft.fft2(array * window))) ** 2

    yy, xx = np.indices(power.shape)
    radius = np.hypot(yy - size // 2, xx - size // 2).astype(int)
    index = np.arange(1, size // 2)
    profile = ndimage.mean(power, radius, index=index)
    distance_nm = size * pixel_nm / index
    background = ndimage.uniform_filter1d(profile, max(5, len(profile) // 12))
    strength = (profile / np.maximum(background, 1e-12) - 1.0) * np.sqrt(2 * np.pi * index)

    rings, taken = [], np.zeros(len(strength), bool)
    for _ in range(8):
        k = int(np.argmax(np.where(taken, -np.inf, strength)))
        if strength[k] < 10.0:
            break
        rings.append((float(distance_nm[k]), float(strength[k])))
        taken[max(0, k - 6):k + 7] = True

    strongest = max((s for _, s in rings), default=0.0)
    atomic = [(d, s) for d, s in rings
              if 0.71 > d > 6.0 * pixel_nm and s >= 0.1 * strongest]

    # A crystal repeats at d, d/2, d/3 ... Those are higher reflection orders of
    # one spacing, not separate column separations, and must not be mistaken for
    # a finer spacing than the crystal really has.
    harmonic = set()
    for d, _ in atomic:
        for parent, _ in atomic:
            if parent <= d * 1.05:
                continue
            order = parent / d
            if abs(order - round(order)) < 0.03 and round(order) >= 2:
                harmonic.add(d)
                break

    if not atomic:
        return ScaleReport(
            resolved=False, spacing_nm=None, spacing_px=None, in_band=False,
            resample=None, chosen_by="none", rings_nm=[], independent_nm=[],
            ambiguous=False,
            warning="No atomic periodicity found; this image is not resolved. "
                    "BlobNet will still return detections and they will be meaningless.")

    independent = sorted(d for d, _ in atomic if d not in harmonic)
    if spacing_nm:
        spacing, chosen_by = float(spacing_nm), "set on the device"
    elif len(independent) >= 3:
        spacing, chosen_by = min(independent), "PROVISIONAL - several independent rings"
    else:
        spacing = min(independent) if independent else min(d for d, _ in atomic)
        chosen_by = "finest non-harmonic ring"

    # More than one independent ring means the choice is a guess. A square net
    # of spacing a shows rings at a and a/sqrt(2); the finer one is not a
    # harmonic, so it survives and gets picked even though the columns are a
    # apart. The value chosen is unchanged, but a caller that cannot see the
    # ring table has to be told, and can settle it by setting spacing_nm.
    ambiguous = not spacing_nm and len(independent) >= 2
    spacing_px = spacing / pixel_nm
    in_band = BAND_PX[0] <= spacing_px <= BAND_PX[1]

    warnings = []
    if ambiguous:
        others = ", ".join(f"{d:.4f}" for d in independent if d != spacing)
        warnings.append(
            f"{len(independent)} independent periodicities: {spacing:.4f} nm was taken "
            f"as the column spacing, but {others} nm would also fit. Set spacing_nm if "
            "this is the wrong one.")
    if not in_band:
        warnings.append(
            f"{spacing_px:.1f} px per column is outside the trained "
            f"{BAND_PX[0]:.0f}-{BAND_PX[1]:.0f} px band; resampling to "
            f"{TARGET_PX:.0f} px before detection.")

    return ScaleReport(
        resolved=True, spacing_nm=spacing, spacing_px=spacing_px, in_band=in_band,
        resample=None if in_band else TARGET_PX / spacing_px, chosen_by=chosen_by,
        rings_nm=[round(float(d), 4) for d, _ in atomic],
        independent_nm=[round(float(d), 4) for d in independent],
        ambiguous=ambiguous, warning=" ".join(warnings))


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
    microscope_device_address = device_property(
        dtype=str,
        default_value="asyncroscopy/instrument/default",
        doc="Tango instrument device, queried for the field of view when a key "
            "carries no pixel size",
    )
    compute_device = device_property(
        dtype=str,
        default_value="cuda",
        doc="PyTorch compute device: 'auto', 'cpu', 'cuda', or a CUDA index such as 'cuda:1'",
    )

    threshold_rel = attribute(
        dtype=float,
        access=AttrWriteType.READ_WRITE,
        doc="Peak cut-off, as a fraction of the brightest point in the heat map",
    )
    pixel_nm = attribute(
        dtype=float,
        access=AttrWriteType.READ_WRITE,
        doc="Pixel size in nm. 0 means take it from the key's metadata or the microscope",
    )
    spacing_nm = attribute(
        dtype=float,
        access=AttrWriteType.READ_WRITE,
        doc="Known column spacing in nm. 0 means measure it from the diffractogram",
    )
    auto_resample = attribute(
        dtype=bool,
        access=AttrWriteType.READ_WRITE,
        doc="Rescale the image when its sampling is outside BlobNet's trained band",
    )
    n_columns = attribute(
        dtype=int,
        access=AttrWriteType.READ,
        doc="Number of atomic columns found by the last call",
    )
    positions = attribute(
        dtype=str,
        access=AttrWriteType.READ,
        doc="JSON-encoded column positions from the last call, in acquired pixels",
    )

    def init_device(self) -> None:
        """Load BlobNet onto the requested compute device."""
        Device.init_device(self)
        self.set_state(DevState.INIT)
        self._threshold_rel = 0.5
        self._pixel_nm = 0.0
        self._spacing_nm = 0.0
        self._auto_resample = True
        self._n_columns = 0
        self._positions: list[list[float]] = []
        self._scale: dict[str, Any] = {}
        self._data_proxy = None
        self._microscope_proxy = None
        self._model = None
        self._find_peaks = None
        self._active_compute_device = "unavailable"

        if _TORCH_IMPORT_ERROR is not None:
            message = (
                "PyTorch is not installed. Run `uv sync --extra blobnet` before "
                f"starting this server. Import error: {_TORCH_IMPORT_ERROR}"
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
                    f"in PyTorch {torch.__version__} (torch.version.cuda={torch.version.cuda!r}). "
                    "Install a CUDA-enabled PyTorch build on this machine."
                )
            if device.type == "cuda":
                # A torch wheel only carries kernels for the architectures it was
                # built for. An RTX 5090 is sm_120 and needs a CUDA 12.8+ build;
                # an older wheel loads and then fails at the first convolution.
                major, minor = torch.cuda.get_device_capability(device)
                architecture = f"sm_{major}{minor}"
                if architecture not in torch.cuda.get_arch_list():
                    raise RuntimeError(
                        f"{torch.cuda.get_device_name(device)} is {architecture}, but "
                        f"PyTorch {torch.__version__} was built only for "
                        f"{torch.cuda.get_arch_list()}. Detection would fail with "
                        "'no kernel image is available for execution on the device'. "
                        "Install a PyTorch built for CUDA 12.8 or newer."
                    )

            self._active_compute_device = str(device)
            self._load_model(root, device)
            self.set_state(DevState.ON)
            accelerator = (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            )
            message = (
                f"BlobNet {self.model_name!r} initialized on "
                f"{self._active_compute_device} ({accelerator})"
            )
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

    def _get_microscope_proxy(self):
        """Return the instrument proxy, or None when it is not reachable."""
        if self._microscope_proxy is None and self.microscope_device_address:
            try:
                self._microscope_proxy = tango.DeviceProxy(self.microscope_device_address)
                self._microscope_proxy.set_timeout_millis(30_000)
            except tango.DevFailed:
                return None
        return self._microscope_proxy

    def _load_image_from_key(self, key: str, data_proxy: Any) -> tuple[np.ndarray, Any]:
        """Resolve a DATA/Tiled key and read its first array dataset."""
        config = json.loads(data_proxy.get_config())
        uri = config.get("uri")
        if not uri:
            raise RuntimeError(
                f"DATA device {self.data_device_address!r} did not provide a Tiled URI"
            )

        client = from_uri(uri)
        try:
            node = client[key]
        except KeyError as exc:
            raise FileNotFoundError(
                f"Could not resolve data key {key!r} from Tiled server {uri!r}"
            ) from exc
        return _read_first_array(node), node

    def _resolve_pixel_nm(self, node: Any, width: int) -> tuple[float, str]:
        """Work out nanometres per pixel, and say where the number came from.

        BlobNet is scale-sensitive in a way segmentation is not, so this has to
        succeed before detection is worth running.
        """
        if self._pixel_nm > 0:
            return self._pixel_nm, "set on the device"

        from_metadata = _pixel_nm_from_metadata(node)
        if from_metadata:
            return from_metadata, "the Tiled key's metadata"

        microscope = self._get_microscope_proxy()
        if microscope is not None:
            try:
                fov_m = float(microscope.get_fov())
                if fov_m > 0:
                    return fov_m * 1e9 / width, (
                        f"{self.microscope_device_address} field of view "
                        f"{fov_m * 1e9:.3f} nm over {width} px")
            except tango.DevFailed:
                pass

        raise RuntimeError(
            "No pixel size available. Write the attribute pixel_nm on this device, "
            "record a pixel size on the Tiled key, or make "
            f"{self.microscope_device_address!r} reachable so its field of view can be used."
        )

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
        if max(height, width) <= tile:
            # The network needs both sides divisible by 8; this trims at most 7 px.
            trimmed_h, trimmed_w = height - height % 8, width - width % 8
            out = np.zeros_like(image)
            out[:trimmed_h, :trimmed_w] = network(image[:trimmed_h, :trimmed_w])
            return out

        total = np.zeros((height, width), np.float32)
        weight = np.zeros((height, width), np.float32)
        fade = np.hanning(tile)[:, None] * np.hanning(tile)[None, :]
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

    def read_spacing_nm(self) -> float:
        return self._spacing_nm

    def write_spacing_nm(self, value: float) -> None:
        self._spacing_nm = value

    def read_auto_resample(self) -> bool:
        return self._auto_resample

    def write_auto_resample(self, value: bool) -> None:
        self._auto_resample = value

    def read_n_columns(self) -> int:
        return self._n_columns

    def read_positions(self) -> str:
        return json.dumps(self._positions)

    @attribute(dtype=str, doc="Scale report from the last call, as JSON")
    def scale(self) -> str:
        """Return what the diffractogram said about the last image."""
        return json.dumps(self._scale)

    @attribute(dtype=str, doc="Compute device and accelerator actually in use")
    def compute_device_in_use(self) -> str:
        """Return the active device, so a client can confirm the GPU is being used."""
        info: dict[str, Any] = {"device": self._active_compute_device}
        if torch is not None and self._active_compute_device.startswith("cuda"):
            device = torch.device(self._active_compute_device)
            major, minor = torch.cuda.get_device_capability(device)
            free, total = torch.cuda.mem_get_info(device)
            info.update(name=torch.cuda.get_device_name(device),
                        compute_capability=f"sm_{major}{minor}",
                        memory_total_gb=round(total / 1e9, 1),
                        memory_free_gb=round(free / 1e9, 1),
                        torch_version=torch.__version__,
                        torch_cuda_version=torch.version.cuda)
        return json.dumps(info)

    @command(dtype_in=str, dtype_out=str)
    def find_columns(self, data_key: str) -> str:
        """Find atomic columns in a DATA/Tiled image key and return a new DATA key.

        The new key holds an (N, 2) array of row and column positions on the grid
        of the image as acquired, with the scale report and the confidences in its
        metadata.
        """
        try:
            data_proxy = self._get_data_proxy()
            image_data, node = self._load_image_from_key(data_key, data_proxy)

            raw = np.squeeze(np.asarray(image_data))
            frames, drift = (raw.shape[-1], None) if raw.ndim == 3 else (1, None)
            if raw.ndim == 3:
                acquired, drift = _combine_frames(raw)
            else:
                acquired = np.asarray(raw, np.float32)

            pixel_nm, pixel_source = self._resolve_pixel_nm(node, acquired.shape[1])
            scale = _measure_scale(acquired, pixel_nm,
                                   self._spacing_nm if self._spacing_nm > 0 else None)

            work = acquired
            factor = scale["resample"] if self._auto_resample else None
            if factor and abs(factor - 1.0) > 1e-3:
                work = ndimage.zoom(acquired, float(factor), order=3)

            heat = self.heat_map(_prepare_image(work))
            assert self._find_peaks is not None
            yx = np.asarray(self._find_peaks(
                heat, threshold_rel=self._threshold_rel,
                min_distance=3, window_size=5), float)
            if yx.size == 0:
                raise ValueError(
                    "No columns found. Lower threshold_rel, or check the scale report; "
                    "an unresolved image yields nothing useful."
                )

            rows = np.clip(np.rint(yx[:, 0]).astype(int), 0, heat.shape[0] - 1)
            cols = np.clip(np.rint(yx[:, 1]).astype(int), 0, heat.shape[1] - 1)
            confidence = heat[rows, cols]

            # Positions go back onto the grid of the image as acquired, so a
            # client never has to know whether resampling happened.
            back = acquired.shape[0] / work.shape[0]
            acquired_yx = yx * back
            analysed_pixel_nm = pixel_nm * back

            neighbours = (cKDTree(yx).query(yx, k=min(7, len(yx)))[0][:, 1:]
                          if len(yx) > 5 else np.zeros((len(yx), 1)))
            median_neighbour_nm = (float(np.median(neighbours[:, 0]) * analysed_pixel_nm)
                                   if len(yx) > 5 else float("nan"))

            self._n_columns = int(len(acquired_yx))
            self._positions = [[float(r), float(c)] for r, c in acquired_yx]
            self._scale = dict(scale)

            metadata = {
                "acquisition_type": "atomic_columns",
                "detector": "blobnet",
                "source_data_key": data_key,
                "model": self.model_name,
                "compute_device": self._active_compute_device,
                "n_columns": self._n_columns,
                "pixel_nm_acquired": pixel_nm,
                "pixel_nm_source": pixel_source,
                "pixel_nm_analysed": analysed_pixel_nm,
                "resample": float(factor) if factor else 1.0,
                "threshold_rel": self._threshold_rel,
                "frames": frames,
                "largest_drift_px": drift,
                "median_neighbour_nm": median_neighbour_nm,
                "confidence": [float(v) for v in confidence],
                "scale": dict(scale),
            }
            if scale["spacing_nm"] and len(yx) > 5:
                error = (median_neighbour_nm - scale["spacing_nm"]) / scale["spacing_nm"] * 100
                metadata["spacing_agreement_pct"] = round(float(error), 1)
                if abs(error) > 25:
                    metadata["spacing_warning"] = (
                        "The detected spacing disagrees with the diffractogram by more "
                        "than 25%. Either the wrong ring was taken as the column spacing "
                        "(set spacing_nm), or the detections are sitting at the network's "
                        "trained spacing rather than following the specimen."
                    )

            key = f"columns_{uuid4().hex}"
            tiled = from_uri(
                json.loads(data_proxy.get_config())["uri"],
                api_key=os.environ.get("ASYNCROSCOPY_TILED_API_KEY", "secret"),
            )
            tiled.write_array(acquired_yx, key=key, metadata=metadata)
            return key
        except Exception as exc:
            message = f"Failed to find columns in DATA key {data_key!r}: {exc}"
            self.error_stream(message)
            raise RuntimeError(message) from exc

    @command(dtype_in=int, dtype_out=str)
    def get_position(self, column_id: int) -> str:
        """Return the position of a one-based column ID as JSON."""
        if column_id < 1 or column_id > len(self._positions):
            raise ValueError(f"Column ID {column_id} does not exist")
        return json.dumps(self._positions[column_id - 1])


if __name__ == "__main__":
    BLOBNET.run_server()
