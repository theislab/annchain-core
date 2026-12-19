# Open design questions

These questions are for contributors. The [specification](spec.md) describes current behavior.

## Plans and files

- How should a step declare a file parameter, such as a model folder or gene mapping table, so the planner
  can check it and a workflow can stage it?
- Should a plan carry resource or environment requirements such as a GPU or a named environment?
- Should the command line keep `then` as the separator between inline steps? Some shells require quoting `!`.

## Steps and checks

- Which value checks, such as checking a mask against a column's categories, justify reading data before a run?
- Should steps declare shape constraints such as the number of PCA components and the widths of input and output?
- Would common writers for opaque values such as fitted models help projects that currently write their own?
- How should one load step create a collection from multiple stores?
