# Types and field handlers

## Registering a type

- `register_type(cls, name=..., handler=...)` registers a class. Names MUST be namespaced.
  A class or name MUST NOT be registered twice in one process.
- Subclasses inherit the registered type. An unregistered annotation triggers one-time loading of the
  `annchain.types` entry points.

## Field handlers

The protocols in `annchain_core.fields` are `ReadOnlyFieldHandler[Value, Field]` and
`FieldHandler[Value, Field, Element]`. `Value` is the registered type, `Field` the parsed field reference
and `Element` the value supplied to `put`.

- `parse(f)` returns a field object from the type’s notation or a Python field reference.
  It raises on invalid input.
- `fields(value)` lists field paths without fetching elements.
- `select(value, fields)` MUST return a fresh container with the requested fields, including
  descendants of prefixes (`None` selects all). Adding, removing or replacing fields MUST leave the source
  and other selections unchanged, even for read-only handlers. Selected elements MAY share storage.
  The handler MUST preserve their meaning or raise. For paths, see [path types](#path-types).
- `put(value, field, element)` adds `element` to `value` as `field`. Only writable handlers provide it.

The engine uses `select` for private plan containers and results unless the handler provides
`project(value, fields)`. The same isolation and data preservation rules apply to both.

Handlers whose field objects differ from tuple paths also provide the following.

- `field_types` is a tuple of classes used to annotate [field parameters](steps.md#field-parameters).
- `path(field)` returns a tuple path for a field object.

A step MUST NOT declare writes to a type with a read-only handler.
Handlers MAY inspect metadata. Steps load and write data.

## Path types

A path type is an `InputPaths` subclass registered with a read-only handler.

- The engine converts plain `InputPaths` to the path type declared by the step.
- `fields(paths)` lists field paths from metadata alone and raises if the paths cannot be read as one value.
- `select(paths, fields)` returns the paths and raises if the requested read is unsupported.
