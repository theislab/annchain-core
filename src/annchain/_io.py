"""Read and write field-addressable stores.

Stores on disk. An AnnData input is a *view*: a base (zarr or ``.h5ad``, only read) plus the output stores steps wrote
for it. A DataFrame is a zarr group in anndata's dataframe encoding. Fields are listed from metadata, never by reading
data.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anndata as ad
import pandas as pd
import zarr
from anndata.experimental import read_elem_lazy

from annchain._fields import RAW_ERROR, Field, X, afield, fields_of, get, put, show
from annchain.types import (
    CPU_FOR_DASK,
    CSC_DATASET,
    CSR_DATASET,
    DASK_CSC,
    DASK_CSR,
    DASK_NUMPY,
    NUMPY,
    SCIPY_CSC,
    SCIPY_CSR,
    WRITERS,
    ZARR_ARRAY,
    ZARR_GROUP,
    accepts,
    is_lazy,
)


def _read(elem) -> Any:
    """``read_elem`` through zarrs (see :func:`reading`); typed loosely, as what it returns depends on the element."""
    with reading():
        return ad.io.read_elem(elem)


ATTR = "annchain"
"""Attrs key of an output store: ``{fields, base, step}``."""
H5 = (".h5ad", ".h5")
_ARRAY_FORMS = {
    "array": (NUMPY, DASK_NUMPY, ZARR_ARRAY),
    "csr_matrix": (SCIPY_CSR, DASK_CSR, CSR_DATASET),
    "csc_matrix": (SCIPY_CSC, DASK_CSC, CSC_DATASET),
}
_FIELD_WRITE_FORBIDDEN = {item for _, lazy, backed in _ARRAY_FORMS.values() for item in (lazy, backed)} | {ZARR_GROUP}
_STORED_ARRAY_FORMS = {item for forms in _ARRAY_FORMS.values() for item in forms} | {ZARR_GROUP}


def open_group(path):
    """The root group of a store: zarr, or an h5py file for ``.h5ad`` (the caller closes it)."""
    if Path(path).suffix in H5:
        import h5py

        return h5py.File(path, "r")
    return zarr.open_group(path, mode="r")


def kind_of(path) -> str:
    """``"anndata"`` or ``"dataframe"``, from a store's encoding."""
    if Path(path).suffix in H5:
        return "anndata"
    enc = zarr.open_group(path, mode="r").attrs.get("encoding-type")
    if enc not in ("anndata", "dataframe"):
        raise ValueError(f"{path} is neither an AnnData nor a DataFrame store (encoding-type {enc!r})")
    return enc


def _columns(g, df: str) -> list[str]:
    return list(g[df].attrs.get("column-order", [])) if df in g else []


def stored_fields(g) -> set[Field]:
    out: set[Field] = {X} if "X" in g else set()
    out |= {(df, c) for df in ("obs", "var") for c in _columns(g, df)}
    for slot in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
        if slot in g:
            out |= {(slot, k) for k in g[slot].keys()}
    return out


def _names(g, df: str) -> pd.Index:
    group = g[df]
    return pd.Index(_read(group[str(group.attrs["_index"])])).astype(str)


def base_hash(obs_names: pd.Index, var_names: pd.Index) -> str:
    """Output stores only combine with the base whose obs and var names they were written for."""
    h = hashlib.sha256()
    for n in (obs_names, var_names):
        h.update("\0".join(n).encode() + b"\1")
    return h.hexdigest()[:16]


class View:
    """A base store and its output stores, read as one AnnData.

    Parameters
    ----------
    base
        A zarr AnnData store or ``.h5ad`` file; only read.
    stores
        Output stores of earlier steps, each written for this base.
    """

    def __init__(self, base: str | Path, stores: Iterable[str | Path] = ()) -> None:
        self.base, self.stores = Path(base), [Path(s) for s in stores]
        g = open_group(self.base)
        try:
            self.has_raw = "raw" in g and g["raw"].attrs.get("encoding-type") != "null"
            self.obs_names, self.var_names = _names(g, "obs"), _names(g, "var")
            self.where = dict.fromkeys(stored_fields(g), self.base)
        finally:
            if self.base.suffix in H5:
                g.close()
        self.hash = base_hash(self.obs_names, self.var_names)
        for s in self.stores:
            meta: Any = zarr.open_group(s, mode="r").attrs[ATTR]
            if meta["base"] != self.hash:
                raise ValueError(f"{s} was written for another base than {self.base} (its obs or var names differ)")
            for f in map(afield, meta["fields"]):
                if f in self.where:
                    raise ValueError(f"{show(f)} is in both {self.where[f]} and {s}")
                self.where[f] = s

    @property
    def fields(self) -> set[Field]:
        return set(self.where)

    def __repr__(self) -> str:
        return f"View({str(self.base)!r}, stores={[str(s) for s in self.stores]})"

    def read(self, fields: Iterable | str = "*", *, backed: bool | str = False) -> ad.AnnData:
        """An AnnData with the obs and var names and only ``fields`` (``"*"``: all of them).

        With ``backed``, arrays of zarr stores stay on disk for a loader to stream: a zarr array or a backed sparse
        dataset, or with ``backed="dask"`` a dask array from anndata's lazy reader (what steps get). Data frames and
        ``uns`` are read. ``.h5ad`` contents are always read.
        """
        return self._read(fields, backed=backed)

    def _load_modes(
        self, requirements: Mapping[Field, list[tuple[str, tuple[str, ...]]]], *, whole: bool
    ) -> dict[Field, str | bool]:
        """Choose load modes from the encodings alone, for all readers of each stored field."""
        by_store: dict[Path, list[Field]] = defaultdict(list)
        for f in requirements:
            if f in self.where:
                by_store[self.where[f]].append(f)
        modes: dict[Field, str | bool] = {}
        for path, fields in by_store.items():
            group = open_group(path)
            try:
                for f in fields:
                    elem = group["X"] if f == X else group[f[0]][f[1]]
                    encoding = elem.attrs.get("encoding-type")
                    eager, lazy, backed = _ARRAY_FORMS.get(encoding, (None, None, None))
                    readers = requirements[f]
                    options: list[tuple[str | bool, str | None]] = [(False, eager)]
                    if eager is not None and _can_back(path, f, encoding):
                        if lazy is not None and any(lazy in forms for _, forms in readers):
                            options.insert(0, ("dask", lazy))
                        if not whole:
                            options.append((True, backed))
                    for mode, form in options:
                        if all(
                            form in forms
                            or (mode == "dask" and form is not None and CPU_FOR_DASK.get(form) in forms)
                            or (not mode and bool(set(forms) - _STORED_ARRAY_FORMS))
                            for _, forms in readers
                        ):
                            modes[f] = mode
                            break
                    else:
                        expected = "; ".join(f"{label} expected {forms}" for label, forms in readers)
                        available = tuple(form for _, form in options if form is not None) or ("eager value",)
                        raise ValueError(f"{path}: {show(f)} can load as {available}; {expected}")
            finally:
                if path.suffix in H5:
                    group.close()
        return modes

    def _read(
        self, fields, *, backed: bool | str = False, modes: Mapping[Field, bool | str] | None = None
    ) -> ad.AnnData:
        if fields == "*" and self.has_raw:
            raise ValueError(RAW_ERROR)
        fields = sorted(self.fields, key=show) if fields == "*" else [afield(f) for f in fields]
        if missing := [show(f) for f in fields if f not in self.where]:
            raise KeyError(f"{self} lacks {missing}")
        adata = ad.AnnData(obs=pd.DataFrame(index=self.obs_names), var=pd.DataFrame(index=self.var_names))
        by_store: dict[Path, list[Field]] = {}
        for f in fields:
            by_store.setdefault(self.where[f], []).append(f)
        with reading():
            for path, fs in by_store.items():
                g = open_group(path)
                try:
                    for f in fs:
                        elem = g["X"] if f == X else g[f[0]][f[1]]
                        mode = modes.get(f, backed) if modes else backed
                        lazy = mode and _can_back(path, f, elem.attrs.get("encoding-type"))
                        put(adata, f, _lazy(elem, mode) if lazy else _read(elem))
                finally:
                    if path.suffix in H5:
                        g.close()
        return adata


def _can_back(path: Path, f: Field, encoding: str | None) -> bool:
    return path.suffix not in H5 and f[0] not in ("obs", "var", "uns") and encoding != "dataframe"


def _lazy(elem, backed: bool | str) -> Any:
    if backed == "dask":
        return read_elem_lazy(elem)
    return elem if hasattr(elem, "shape") else ad.io.sparse_dataset(elem)


def open_view(
    base: str | Path, stores: Sequence[str | Path] = (), *refs, uns_keys: Sequence[str] = (), backed: bool = True
) -> ad.AnnData:
    """``refs`` (:mod:`anndata.acc` references or JSON fields) and ``uns_keys`` of a base and its output stores.

    For training code: the same call as ``boundannbatch.open_adata(path, *refs, uns_keys=...)``, reading across a
    base and its output stores, with arrays left on disk.
    """
    return View(base, stores).read([*refs, *(("uns", k) for k in uns_keys)], backed=backed)


@contextmanager
def _write_settings():
    with reading(), ad.settings.override(auto_shard_zarr_v3=True):
        yield


@contextmanager
def reading():
    """Zarrs' codec pipeline: a slice of a sharded array reads only the chunks it needs (zarr's own reads the shard)."""
    with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}):
        yield


def check_field_write(where: str, f: Field, *, forms: tuple[str, ...] = (), value: Any = None) -> None:
    """Apply the same field persistence policy to declarations and actual values."""
    if forbidden := _FIELD_WRITE_FORBIDDEN.intersection(forms):
        raise TypeError(
            f"{where} {show(f)} may produce a lazy or on-disk value ({', '.join(sorted(forbidden))}); "
            "write the result of an explicit materialization step"
        )
    pending = [value]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if is_lazy(item) or isinstance(item, zarr.Group):
            raise TypeError(f"{where} {show(f)} contains a lazy or on-disk value; materialize lazy output explicitly")
        if isinstance(item, Mapping | list | tuple) and id(item) not in seen:
            seen.add(id(item))
            pending.extend(item.values() if isinstance(item, Mapping) else item)


def write_store(
    path: str | Path,
    obs_names: pd.Index,
    var_names: pd.Index,
    fields: Mapping[Field, Any],
    *,
    base: str,
    step: dict | None,
) -> None:
    """Write a store containing the declared output fields.

    An output store: the obs and var names, ``fields`` (field -> value), and attrs naming the fields, the base they
    belong to and what wrote them.
    """
    o = ad.AnnData(obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names))
    for f, value in fields.items():
        check_field_write(f"write: {str(path)!r}", f, value=value)
        put(o, f, value)
    with _atomic(path) as tmp, _write_settings():
        o.write_zarr(tmp)
        zarr.open_group(tmp, mode="r+").attrs[ATTR] = {"fields": [list(f) for f in fields], "base": base, "step": step}


def write_dataframe(path: str | Path, df: pd.DataFrame, *, step: dict | None = None) -> None:
    """A DataFrame as a zarr store; ``step`` records what wrote it."""
    with _atomic(path) as tmp, _write_settings():
        ad.io.write_elem(zarr.open_group(tmp, mode="w", zarr_format=3), "/", df)
        zarr.open_group(tmp, mode="r+").attrs[ATTR] = {"step": step}


def write_base(path: str | Path, adata: ad.AnnData, *, step: dict | None = None) -> None:
    """A new AnnData written whole, as a new base; ``step`` records what wrote it."""
    for f in fields_of(adata):
        check_field_write(f"write: {str(path)!r}", f, value=get(adata, f))
    with _atomic(path) as tmp, _write_settings():
        adata.write_zarr(tmp)
        zarr.open_group(tmp, mode="r+").attrs[ATTR] = {"step": step}


def write_artifact(path: str | Path, value: Any, type_id: str) -> None:
    """Publish the complete file or directory written by a registered provider."""
    if not accepts(value, (type_id,)):
        raise TypeError(f"write: {str(path)!r} expected {type_id!r}, got {type(value).__name__}")
    with _atomic(path) as tmp:
        WRITERS[type_id](value, tmp)
        if tmp.is_symlink() or not (tmp.is_file() or tmp.is_dir()):
            raise ValueError(f"write: writer for {type_id!r} did not create an artifact at {path}")


def remove_written(path: str | Path) -> None:
    """Roll back an output this invocation published earlier."""
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def _atomic(path: str | Path):
    """Stage next to the destination and publish the complete file or directory."""
    final = _new(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{final.name}.partial-", dir=final.parent) as stage:
        tmp = Path(stage) / final.name
        yield tmp
        if tmp.is_file():
            # A hard link publishes a file without replacing a concurrent writer's result.
            os.link(tmp, final)
        else:
            _new(final)
            tmp.rename(final)


def read_dataframe(path: str | Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    g = zarr.open_group(path, mode="r")
    if columns is None:
        return _read(g)
    key = str(g.attrs["_index"])
    index = pd.Index(_read(g[key]), name=None if key == "_index" else key)
    return pd.DataFrame({c: _read(g[c]) for c in columns}, index=index)


def dataframe_columns(path: str | Path) -> set[Field]:
    order: Any = zarr.open_group(path, mode="r").attrs.get("column-order", [])
    return {(c,) for c in order}


def _new(path) -> Path:
    if Path(path).exists() or Path(path).is_symlink():
        raise FileExistsError(f"{path} exists")
    return Path(path)


def _recorded(path: str | Path) -> Any:
    """What a store records wrote it (a plan and what it read, or a step), if anything."""
    if not Path(path).is_dir():
        return None
    try:
        attrs: Any = zarr.open_group(path, mode="r").attrs.get(ATTR, {})
        return attrs.get("step")
    except (OSError, ValueError, KeyError):
        return None


def _paths(src: Any) -> list[str]:
    if isinstance(src, Mapping) and set(src) == {"type", "path"}:
        return [str(src["path"])]
    return [str(p) for p in src] if isinstance(src, list) else [str(src)]


def _fingerprint(path: str) -> Any:
    """What resume knows of a store a plan read.

    What an annchain store records wrote it, else (a base) its obs and var names. A base is never rewritten in place
    (design §3); one with other names is another base.
    """
    if not Path(path).exists():
        return {"missing": str(Path(path).resolve())}
    if (recorded := _recorded(path)) is not None:
        return recorded
    if kind_of(path) == "dataframe":
        index = read_dataframe(path, columns=[]).index.astype(str)
        return {"index": base_hash(index, pd.Index([])), "columns": sorted(c for (c,) in dataframe_columns(path))}
    return {"base": View(path).hash}
