"""
pod_shim — makes fisher_lab's data loaders read from pod_data.npz instead of the
raw PRONOSTIA / NASA trees, so the experiments run on a machine that has only the
0.19 MB export (e.g. a GPU pod) rather than the full multi-GB datasets.

Import this BEFORE anything that calls fl.load_bearing_rms / fl.load_battery_capacity:

    import pod_shim            # noqa: F401  (patches fisher_lab on import)
    import fisher_lab as fl

Keys in pod_data.npz:  'L:<bearing>' Learning_set, 'F:<bearing>' Full_Test_Set,
'B:<cell>' raw discharge capacities.
"""
import os

import numpy as np

import fisher_lab as fl

_HERE = os.path.dirname(os.path.abspath(__file__))
_NPZ = os.path.join(_HERE, "pod_data.npz")

if not os.path.exists(_NPZ):
    raise FileNotFoundError(f"pod_shim needs {_NPZ}")

_D = {k: v for k, v in np.load(_NPZ).items()}


def _tag_for(root):
    r = str(root).replace("\\", "/").rstrip("/")
    if r.endswith("Learning_set"):
        return "L"
    if r.endswith("Full_Test_Set"):
        return "F"
    if r.endswith("Test_set"):
        return "F"          # only the full records were exported
    return None


def load_bearing_rms(bearing_dir, use_cache=True):
    d = str(bearing_dir).replace("\\", "/").rstrip("/")
    name = d.rsplit("/", 1)[-1]
    tag = _tag_for(d.rsplit("/", 1)[0])
    for key in ([f"{tag}:{name}"] if tag else []) + [f"L:{name}", f"F:{name}"]:
        if key in _D:
            return _D[key]
    raise KeyError(f"{bearing_dir!r} not in pod_data.npz")


def list_bearings(root=None):
    root = fl.PRONOSTIA_LEARN if root is None else root
    tag = _tag_for(root) or "L"
    names = sorted(k.split(":", 1)[1] for k in _D if k.startswith(f"{tag}:"))
    base = str(root).replace("\\", "/").rstrip("/")
    return [f"{base}/{n}" for n in names]


def load_battery_capacity(cell, root=None, eol_frac=0.80):
    caps = _D[f"B:{cell}"]
    c_nom = float(caps[0])
    c_eol = eol_frac * c_nom
    return np.clip((caps - c_eol) / (c_nom - c_eol + 1e-8), 0.0, 1.0), caps


fl.load_bearing_rms = load_bearing_rms
fl.list_bearings = list_bearings
fl.load_battery_capacity = load_battery_capacity

# load_bearing_set builds on the two patched primitives, so re-bind its globals
_orig_set = fl.load_bearing_set


def load_bearing_set(root=None, min_cycles=30):
    root = fl.PRONOSTIA_LEARN if root is None else root
    out = {}
    for d in list_bearings(root):
        name = d.rsplit("/", 1)[-1]
        rms = load_bearing_rms(d)
        if rms is None or len(rms) < min_cycles:
            continue
        hi = fl.monotone_hi(rms)
        out[name] = dict(rms=rms, hi=hi, beta_raw=fl.estimate_beta(hi),
                         cond=fl.bearing_condition(name))
    return out


fl.load_bearing_set = load_bearing_set

print(f"[pod_shim] {len(_D)} arrays loaded from pod_data.npz; "
      f"fisher_lab loaders patched", flush=True)
