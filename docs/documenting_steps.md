# Documenting a step

A step’s `@step` declaration already says what it reads, writes and makes. Its docstring says the rest: what it
computes, what its parameters mean, and what it costs.

## The docstring

1. **A summary line**: what the step computes.

2. **The method**: the library and settings it uses, and how close its results are across the representations it takes
   (see the {doc}`specification <spec>`), such as the solver a PCA uses for numpy and for dask input.

3. **`Parameters`**, NumPy style: what each keyword parameter means; the contract names the data inputs. Types and
   defaults come from the annotations; leave them out.

4. **`Notes`**: the cost. Which representations it takes (in memory, lazy, backed), what it loads into memory or
   densifies, and the dtype it computes and writes in. annchain does not track representations, so only the docstring
   can say this.

5. **`Examples`**: one or more plan steps in YAML, with real field names, as a plan gives the step:

   ```text
   Examples
   --------
   - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, hvg], out: [obsm, pca]}
   ```

Leave out the fields it reads and writes, its new outputs and its targets: they come from the declaration.

## The rest, from the declaration

With `annchain.sphinxext` in a package’s `conf.py`, a step is documented as a plan uses it, by its registered name:
its signature, its docstring, its contract, its examples (or, without any, a line with its required parameters), and
a table of its parameters with their defaults and descriptions. The contract lists each data input with its type and
what the step reads and writes through it, each parameter with its type, then its new outputs and its targets, each
kind of field in its own colour. A template shows as a plan writes a field, `[varm, {out[1]}]`. Set
`annchain_fields_doc` to the document that explains the type’s fields, and `Field` in the signature links there.

```python
extensions = [..., "annchain.sphinxext"]
```

`autostep` documents one step, `autosteps` every installed step whose name starts with a prefix, such as `anndata:`.
`` {annchain-step}`anndata:add_pca` `` links to one.

```rst
.. autostep:: anndata:add_pca

.. autosteps:: anndata:
```

The worked example’s steps ({doc}`new_type`), documented this way:

```{eval-rst}
.. autosteps:: example:
```
