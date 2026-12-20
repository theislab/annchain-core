# Documenting a step

A step’s `@step` declaration already says what it reads, writes and makes. Its docstring says the rest: what it
computes and what its parameters mean.

## The docstring

1. **A summary line**: what the step computes.

2. **The description** names the library and settings, the [representations](spec/steps.md#representations-and-conversions)
   the step accepts, the dtypes it writes and any numerical tolerance. For example, mention when PCA uses
   different solvers for NumPy and Dask inputs. Avoid promises about conversion costs, copies or peak memory.
   These depend on the representation and the handler.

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
