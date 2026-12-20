"""Types: :func:`register_type` names a class and, for one made of fields, gives its field handler."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from annchain_core.fields import ReadOnlyFieldHandler


def path_of(handler: ReadOnlyFieldHandler, field: Any) -> tuple:
    """``field``, as ``handler.parse`` gives it, as a tuple path: through ``handler.path`` where the handler has one."""
    path = getattr(handler, "path", None)
    return tuple(path(field)) if path is not None else field


def parse_path(handler: ReadOnlyFieldHandler, field: object) -> tuple:
    """``field``, in the type's notation, parsed by ``handler``, as a tuple path."""
    return path_of(handler, handler.parse(field))


@dataclass(frozen=True)
class RegisteredType:
    """A registered class, or an opaque one."""

    cls: Any
    name: str
    handler: ReadOnlyFieldHandler | None = None

    def select(self, value: Any, fields: Iterable[tuple] | None, *, project: bool = False) -> Any:
        """Build a step input or a private plan container. Opaque values pass through."""
        if self.handler is None:
            return value
        select = self.handler.select
        if project:
            select = getattr(self.handler, "project", select)
        result = select(value, fields)
        if result is value and not is_paths(self.cls):
            raise ValueError(f"{self.name}: the handler must return a private container")
        return result

    def holds(self, value: object) -> bool:
        """Whether ``value`` is of this type, by ``isinstance``."""
        try:
            return isinstance(value, self.cls)
        except TypeError:  # an unregistered generic, such as list[int]: its container only
            return isinstance(value, self.cls.__origin__)


TYPES: dict[type, RegisteredType] = {}


@functools.cache
def load_entry_points(group: str) -> None:
    """Load every entry point of ``group``, once."""
    for ep in entry_points(group=group):
        ep.load()


def register_type[T](cls: type[T], *, name: str, handler: ReadOnlyFieldHandler[T, object] | None = None) -> type[T]:
    """Register class ``cls``, or a generic such as ``list[pd.DataFrame]``, as type ``name``.

    ``handler`` for a type made of fields.
    """
    if ":" not in name:
        raise ValueError("use a namespaced type name, such as 'example:frame'")
    if cls in TYPES:
        raise ValueError(f"{cls!r} is already registered as {TYPES[cls].name!r}")
    if other := [c for c, t in TYPES.items() if t.name == name]:
        raise ValueError(f"{name!r} already names {other[0]!r}")
    TYPES[cls] = RegisteredType(cls, name, handler)
    return cls


def type_of(annotation: Any) -> RegisteredType:
    """The registered type of a class (loading the ``annchain.types`` entry points once); else opaque."""
    annotation = object if annotation is Any else annotation
    if annotation not in TYPES:
        load_entry_points("annchain.types")
    if annotation in TYPES:
        return TYPES[annotation]
    for c in annotation.__mro__ if isinstance(annotation, type) else ():
        if c in TYPES:
            return TYPES[c]
    if isinstance(annotation, UnionType):
        return RegisteredType(annotation, " | ".join(a.__qualname__ for a in annotation.__args__))
    return RegisteredType(annotation, getattr(annotation, "__qualname__", repr(annotation)))


@dataclass(frozen=True)
class InputPaths:
    """Paths bound to a step input; the step opens them. One path, or several read as one (a base and its stores).

    A subclass registered with a field handler is a *path type*: its handler lists the fields the files hold from their
    metadata, so the planner checks what a load reads as it checks an in-memory value. A step input annotated with it
    takes plain ``InputPaths`` too, as a plan file gives them.
    """

    paths: tuple[Path, ...]

    def __init__(self, paths: str | Path | Iterable[str | Path]) -> None:
        paths = [paths] if isinstance(paths, str | Path) else paths
        object.__setattr__(self, "paths", tuple(Path(p) for p in paths))
        if len(self.paths) == 0:
            raise ValueError("InputPaths needs a path")

    @property
    def path(self) -> Path:
        """The one path."""
        if len(self.paths) != 1:
            raise ValueError(f"{self} has several paths")
        return self.paths[0]


def is_paths(cls: object) -> bool:
    """Whether ``cls`` is :class:`InputPaths` or a path type."""
    return isinstance(cls, type) and issubclass(cls, InputPaths)


def coerce_paths(t: RegisteredType, value: Any) -> Any:
    """Plain :class:`InputPaths` given for path type ``t``, as ``t``; any other value as it is."""
    return t.cls(value.paths) if type(value) is InputPaths and is_paths(t.cls) else value


@dataclass(frozen=True)
class OutputPath:
    """Where a step writes.

    A step parameter annotated ``OutputPath`` takes a path that must not exist; the step writes there.
    ``overwrite`` is for the engine: what is there is removed just before the step runs, not before the plan, so the
    step always gets a path that does not exist (and ``overwrite`` false). In a plan file it is
    ``{path: ..., overwrite: true}``.
    """

    path: Path
    overwrite: bool = False
