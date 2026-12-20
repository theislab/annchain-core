# Types and field handlers

The [planner](../spec.md#planning-checks) uses field names. The handler builds private selections for
[steps](steps.md#how-a-step-is-called), which can borrow the underlying data. See the
[DataFrame implementation](../new_type.md) for a complete example.

## Registering a type

- Register a type with `register_type(cls, name=..., handler=...)`. The example registers `pd.DataFrame`
  as `example:frame` with a handler for columns.
- Type names MUST be namespaced. Each class and name MUST be registered only once per process,
  even for the same definition.
- A subclass of a registered class is of that type.
- When an annotation is not registered, the `annchain.types` entry points are loaded once, so a package can register
  its types on import.

## Field handlers

The protocols in `annchain_core.fields` are `ReadOnlyFieldHandler[Value, Field]` and
`FieldHandler[Value, Field, Element]`. `Value` is the registered type, `Field` the parsed field reference
and `Element` the value supplied to `put`.

- `parse(f)`: a field object from the type's notation, such as a JSON list, or from a Python value that names a field.
  It raises on anything else.
- `fields(value)` lists field paths without fetching elements. The engine uses those paths for planning,
  output checks and field release.
- `select(value, fields)` MUST return a fresh container with the requested fields, including
  descendants of prefixes (`None` selects all). Adding, removing or replacing fields MUST leave the source
  and other selections unchanged, even for read-only handlers. Selected elements MAY share storage.
  The handler MUST preserve their meaning or raise. For paths, see [path types](#path-types).
- `put(value, field, element)` adds `element` to `value` as `field`. Only writable handlers provide it.

By default the engine also uses `select` to build private containers and results. A handler MAY provide
`project(value, fields)` for this purpose under the same requirements. This lets a type preserve data in
a whole result even when it refuses whole-object reads by steps.

Handlers whose field objects differ from tuple paths also provide the following.

- `field_types` is a tuple of classes used to annotate [field parameters](steps.md#field-parameters).
- `path(field)` returns a tuple path for a field object.

A type SHOULD document any conversions by `select` and `put`. A plugin MAY name
[representations](steps.md#representations-and-conversions) and provide helpers for steps to check them.
A step MUST NOT declare writes to a type with a read-only handler.

Handlers MAY inspect metadata. Steps load and write data.

## Path types

A path type is an `InputPaths` subclass registered with a read-only handler.

- The engine converts plain `InputPaths` to the path type declared by the step.
- `fields(paths)` lists field paths from metadata alone and raises if the paths cannot be read as one value.
  Storage details stay with the plugin. In the [example plan](../spec.md#example), the handler for `FramePaths` lists the columns of `counts.zarr`.
- `select(paths, fields)` returns the paths and raises if the requested read is unsupported.
