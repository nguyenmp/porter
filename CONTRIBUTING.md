# Contributing

Run these checks before you send a change. Each one runs in the pinned Go
container, so every contributor gets the same toolchain:

```sh
make test
make vet
make deadcode
```

`make deadcode` reports functions that no reachable code calls, so a removal
does not leave a helper behind. It counts test code as a caller, so a helper
used only by a test is not reported. The tool version is pinned in the
Makefile; the findings change only when that pin changes.

By submitting a contribution to this project, you grant the maintainer a
perpetual, irrevocable, worldwide, royalty-free license to use, modify,
sublicense, and distribute your contribution under any license terms,
including commercial ones.
