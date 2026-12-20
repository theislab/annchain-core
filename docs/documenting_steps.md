# Documenting a step

A step’s `@step` declaration already says what it reads, writes and makes. Its docstring says the rest: what it
computes and what its parameters mean.

## The docstring

1. **A summary line**: what the step computes.

2. **The description**: the library and settings it uses; which representations it takes or refuses (in memory, lazy,
   backed) and how close its results are across them (see the [step contract](spec/steps.md#representations-and-conversions)), such as the solver a PCA
   uses for numpy and for dask input; and the dtypes it writes. annchain does not track representations, so only the
   docstring can say this. Leave out the cost, what it reads, copies or holds in memory.

3. **`Parameters`**, NumPy style: what each keyword parameter means; the declaration names the data inputs. Types and
   defaults come from the signature; leave them out.

4. **`Examples`**: one or more plan steps in YAML, with real field names, as a plan gives the step:

   ```text
   Examples
   --------
   - {step: "scanpy:pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, hvg], out: [obsm, pca]}
   ```

## The rest, from the declaration

With `annchain_core.sphinxext` in `conf.py`, `autostep` documents a step by its registered name, or every installed step a
pattern matches; `` {annchain-step}`scanpy:pca` `` links to one. Under its signature, a step lists what it reads,
writes and makes, each field as its body indexes it, such as `adata[A.varm[out[1]]]`.

```python
extensions = [..., "annchain_core.sphinxext"]
```

```rst
.. autostep:: scanpy:pca

.. autostep:: anndata:*
```

The worked example’s steps ({doc}`new_type`), documented this way:

```{eval-rst}
.. autostep:: example:*
```
