# M0 validation record

Validated on 2026-09-18 in the repository's `.venv`:

| Component | Observed version |
| --- | --- |
| Python | 3.12.14 |
| Platform | macOS 26.6.2, arm64 |
| PyTorch | 2.14.0 |
| pytest | 9.1.1 |
| Ruff | 0.16.8 |
| Matplotlib (optional example) | 3.11.2 |

The editable package built and installed successfully with
`python -m pip install --no-build-isolation -e '.[dev,viz]'` after installing
the build/development dependencies in the virtual environment.

| Check | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | **48 passed**, 0.74 s |
| `.venv/bin/ruff check .` | Passed |
| `.venv/bin/ruff format --check .` | Passed |
| `.venv/bin/python -m pip check` | No broken requirements |
| `examples/lif_response.py` | Generated `outputs/lif_response.png`; visually inspected |

The tests cover analytical passive decay, subthreshold equilibrium in both
supported dtypes, exact threshold comparison, reset and refractory release,
constant-drive first-spike and interspike timing at three timesteps, discarded
refractory input, distinct reset voltage, batching/replay equivalence, invalid
inputs, no autograd and no change to global RNG state. They do not assert emergent
memory behavior or validate M1/M2 functionality.

An initial test invocation started before the editable install completed and
failed import collection. After installation completed, the full suite above
passed. Network access for dependency installation required the environment's
approval mechanism. For the plot run, `MPLCONFIGDIR=/private/tmp/snn-mpl` supplied
a writable Matplotlib cache location; this is not required on an unrestricted
local setup.

## Installed package snapshot

This is an environment observation, not a portable lockfile or a claim that every
version allowed by `pyproject.toml` was tested. The local project was editable at
version 0.1.0. No cross-platform or GPU verification was performed.

```text
contourpy==1.4.0
cycler==0.12.1
filelock==4.0.0
fonttools==4.65.0
fsspec==2026.7.0
iniconfig==2.3.0
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
networkx==3.6.1
numpy==2.5.3
packaging==26.3
pillow==12.3.0
pluggy==1.6.0
Pygments==2.21.0
pyparsing==3.3.2
pytest==9.1.1
python-dateutil==2.9.0.post0
ruff==0.16.8
setuptools==84.0.0
six==1.17.0
sympy==1.14.0
torch==2.14.0
typing_extensions==4.16.0
```

The repository had no commits at initialization. This record describes the
initial working tree; no commit, remote or publishing operation was performed.
