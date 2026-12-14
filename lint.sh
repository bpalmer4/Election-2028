#!/bin/zsh
# Lint Python files: ruff format, ruff check --fix, mypy (strict, per pyproject.toml),
# then list any type/lint overrides so they stay visible.
#
#   ./lint.sh                   # src/ and run.py
#   ./lint.sh src/election/charts some_file.py

cd "${0:A:h}" || exit 1
(( $# )) || set -- src run.py

echo "=== ruff format"
uv run ruff format "$@"
echo "\n=== ruff check"
uv run ruff check --fix "$@"
echo "\n=== mypy"
uv run mypy "$@"

echo "\n=== overrides (type:, noqa, pyright:, pragma, cast, typing.Any, overload)"
grep -rn --include='*.py' -E '# type: |# noqa: |# pyright: |# pragma: no cover|cast\(|typing\.Any|@.*overload' "$@"
true
