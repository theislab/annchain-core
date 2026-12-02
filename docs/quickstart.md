# Quickstart

annchain works on {class}`~anndata.AnnData` objects: {mod}`annchain.pp` preprocesses them, {mod}`annchain.tl` computes on them and {mod}`annchain.pl` plots them.

```python
import numpy as np
from anndata import AnnData

import annchain

adata = AnnData(np.random.normal(size=(20, 10)))

annchain.pp.basic_preproc(adata)
annchain.tl.basic_tool(adata)
annchain.pl.basic_plot(adata)
```

The {doc}`tutorials <notebooks/example>` go into more detail and the {doc}`API reference <api>` lists every function.
