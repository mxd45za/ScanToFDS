# Contributing

## Reporting Issues

Include your operating system, Python version, command, expected and actual results, and the shortest steps needed to reproduce the issue. For export issues, you can attach a sanitized `.fds` excerpt and the relevant checks from its matching JSON report. For recognition issues, share a minimal example you have permission to publish or link to the original release. Include the source and its license.

## Submitting Changes

1. Create a branch from the default branch and keep each pull request focused on one issue.
2. For changes involving models, material presets, or third-party code, document the source and what changed. Preserve upstream attribution and licenses.
3. In the pull request, explain why the change is needed, how to reproduce the issue, and which export and solver checks you ran.

## Validating Changes

From the project root, run the following commands with a Python environment that has the project dependencies installed. Use an XYZRGB `sample.ply` with coordinates in metres and Z pointing up.

```sh
python source/scantofds.py --check
python source/scantofds.py sample.ply --out result/smoke.fds --no-progress
```

Confirm that the `.fds` file and its matching `.json` report were generated, then review the geometry and thermal checks. A successful export confirms that the input passed the export checks. If you also ran FDS or GFDS, report the solver version and outcome. For browser changes, test the default English interface and the Chinese interface with `--CN`.

Check that the diff contains only changes relevant to your pull request. Keep unrelated local point clouds and photos, caches, exports, and Python environments out of the pull request. [Case sources and licenses](README.md#case-sources)
