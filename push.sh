#!/bin/bash
# Push to GitHub and raise the version with every push: 00.90.00 -> 00.90.01 -> ...
# The very first push (nothing on the remote yet) keeps the current version.
# Use this instead of a plain `git push`.
set -e
cd "$(dirname "$0")"
if [ -n "$(git status --porcelain)" ]; then echo "Uncommitted changes: commit them first." >&2; exit 1; fi
branch=$(git rev-parse --abbrev-ref HEAD)
if git ls-remote --exit-code --heads origin "$branch" >/dev/null 2>&1; then
  ./bump_version.sh --next
  v=$(cat VERSION)
  git add VERSION swift/Sources/SharpenerCore/Version.swift
  git commit -q -m "Version $v

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
else
  ./bump_version.sh
  git add VERSION swift/Sources/SharpenerCore/Version.swift
  git diff --cached --quiet || git commit -q -m "Version $(cat VERSION)"
  v=$(cat VERSION)
fi
git tag -f "v$v" >/dev/null
git push -u origin "$branch" "v$v"
echo "pushed version $v"
