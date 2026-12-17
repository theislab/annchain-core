# Documenting a step

A step’s `@step` declaration already says what it reads, writes and makes. Its docstring says the rest: what it
computes, what its parameters mean, and what it costs.

## The docstring

1. **A summary line**: what the step computes.
2. **The method**: the library and settings it uses, and how close its results are across the representations it takes
   (see the {doc}`specification <spec>`), such as the solver a PCA uses for numpy and for dask input.
3. **`Parameters`**, NumPy style: what each keyword parameter means; the contract names the data inputs. Types and defaults come from the annotations; leave them
   out.
4. **`Notes`**: the cost. Which representations it takes (in memory, lazy, backed), what it loads into memory or
   densifies, and the dtype it computes and writes in. annchain does not track representations, so only the docstring
   can say this.

Leave out the fields it reads and writes, its new outputs and its targets: they come from the declaration.

## Its contract, from the declaration

With `annchain.sphinxext` in a package’s `conf.py`, Sphinx documents each step as a function and adds its contract
under the docstring: its registered name, the fields it reads of each input (or the whole input), the fields it writes,
its new outputs and its targets. A field parameter shows as its name, a template as a plan writes a field,
`[varm, {out[1]}]`.

```python
extensions = [..., "annchain.sphinxext"]
```

It works with `autofunction`, `automodule` and `autosummary`. The worked example’s `add_ratio`
({doc}`new_type`), documented this way:

```{eval-rst}
.. autofunction:: frames.add_ratio
```
