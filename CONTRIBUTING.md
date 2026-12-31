# Contributing to DeepArcade

Thanks for your interest in DeepArcade. Contributions that make the players stronger, the evaluation fairer, or the documentation clearer are all welcome.

## Getting set up

DeepArcade targets Python 3.10 or newer. From a fresh clone:

```sh
python -m pip install -e ".[dev]"
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
```

The test suite is the same one CI runs on every pull request, so a
green local run is a good predictor of a green CI run.

The native C++ engine builds and tests separately:

```sh
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j
ctest --test-dir native/build --output-on-failure
```

CI runs a separate Native workflow on every pull request, so run the
native suite locally before opening one that touches `native/`.

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   or anything that changes reported numbers, please open an issue
   first so the design can be agreed before code is written.
2. Fork the repository, create a branch from `main`, and keep the
   change focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure `python -m pytest tests -q` passes, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

DeepArcade results only mean something if the evaluation stays
honest. Contributions are held to the same standard as the existing
code:

- **Trained means trained.** Learned players earn their tier from
  training, not hand-tuned rules dressed up as learning. Heuristics are
  labeled as heuristics.
- **Same seeded games.** Player comparisons run on identical seeded game
  sets, and reported scores state the seed set and game count behind
  them.
- **Native parity is enforced.** The C++ engine replays golden fixtures
  generated from the Python reference. A native change that moves
  behavior updates the fixtures deliberately, with the reason stated,
  never silently.
- **Numbers carry their context.** Training claims state episodes or
  steps, the board configuration, and whether a result is a fixture or a
  full evaluation.
- **Determinism where promised.** Seeded evaluation stays reproducible.
  A change that breaks a pinned reference action needs a clear account
  of why.

## Data policy

Please do not include large checkpoints, training run directories, or
generated media in pull requests unless a maintainer asks for them.
Code, tests with small fixtures, aggregate results, and documentation
are all welcome.

## Code style

Match the style of the surrounding code: plain Python, clear names,
docstrings that state what a function guarantees, and tests that pin
behavior with known answers where possible. There is no separate
formatter config in the repository, so consistency with nearby code is
the guide.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.
