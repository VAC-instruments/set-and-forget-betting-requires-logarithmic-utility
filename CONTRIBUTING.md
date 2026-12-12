# Contributing

Bug reports, questions and pull requests are welcome.

## Report a problem

Open an issue at <https://github.com/VAC-instruments/set-and-forget-betting-requires-logarithmic-utility/issues>. Include:

- the paper folder and the command you ran;
- what you expected and what you got, with the full error message;
- your operating system, your Python version, and the versions of NumPy, SciPy and
  Matplotlib (`python -m pip list` shows them).

If a number in the paper does not reproduce, name the table, figure or number, and the
notebook you ran.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Set up a checkout

```bash
git clone https://github.com/VAC-instruments/set-and-forget-betting-requires-logarithmic-utility.git
cd set-and-forget-betting-requires-logarithmic-utility/papers/set-and-forget-betting-requires-logarithmic-utility
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt pytest
```

## Run the checks

The paper folder's checks, from inside that folder:

```bash
python smoke_test.py
python -m pytest -q tests
cd notebooks
for nb in [0-9]_*.py; do python "$nb"; done
cd ..
python ../../.github/check_outputs.py
```

The last command compares the numbers and tables rewritten by the notebooks with the
committed ones. It does not compare figures, since a figure's bytes can differ between
systems.

The lint and the spelling check, from the repository root:

```bash
python -m pip install "ruff==0.17.3" "typos==1.51.1"
ruff check --select E4,E7,E9,F .
typos
```

CI runs the checks of `papers/set-and-forget-betting-requires-logarithmic-utility` against
Python 3.10 to 3.14, each on Linux, macOS and Windows. It runs them on every push to main, on every pull
request and once a month. On every push to main and every pull request it also runs the lint and
the spelling check. A monthly job checks the links in the Markdown files and the citation files.

## What a pull request should include

- A description of the problem it fixes and of how you checked the fix.
- No change to a recorded figure, table or number. The paper folder reproduces one
  version of the paper, so its printed numbers stay as they are. If you think one of them
  is wrong, open an issue first.

## License

By opening a pull request, you agree that your contribution is licensed under the
[MIT license](LICENSE) of this repository.
