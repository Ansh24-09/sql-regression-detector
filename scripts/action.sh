#!/usr/bin/env bash
# Body of the GitHub Action (see action.yml, which sets the INPUT_* variables).
set -euo pipefail

work="$(mktemp -d "$RUNNER_TEMP/sqlregress.XXXXXX")"   # one per use, so a job can run the action twice
base="$work/base"
report="$work/report.md"
json="$work/report.json"
bin="$RUNNER_TEMP/sqlregress-venv/bin"
token="${GITHUB_TOKEN:-}"
unset GITHUB_TOKEN   # only the comment step needs it

die() { echo "::error title=SQL plan check::$1"; exit 1; }
# In container jobs the workspace can belong to another user, which git refuses by default.
repo_git() { git -c safe.directory='*' -C "$GITHUB_WORKSPACE" "$@"; }

cd "$GITHUB_WORKSPACE"
repo_git rev-parse --git-dir >/dev/null 2>&1 || die "No repository found. Run actions/checkout before this action."

# --- Find the commit to compare against ---------------------------------
ref="${INPUT_BASE_REF:-}"
if [ -z "$ref" ] && [ -n "${PR_BASE_SHA:-}" ]; then
  ref="$PR_BASE_SHA"
  # The checked-out merge commit can be built on a newer base than the event recorded.
  if [ "$(repo_git rev-parse HEAD)" = "$GITHUB_SHA" ]; then
    parents="$(repo_git cat-file -p HEAD | sed -n '/^$/q; s/^parent //p')"
    if [ "$(wc -w <<<"$parents")" -eq 2 ]; then ref="$(head -n 1 <<<"$parents")"; fi
  fi
fi
[ -n "$ref" ] || die "Nothing to compare with. Run on pull_request, or set base-ref."

sha="$(repo_git rev-parse --verify --quiet "$ref^{commit}" || true)"
if [ -z "$sha" ]; then
  depth=()   # a depth on a full clone would cut its history
  if [ "$(repo_git rev-parse --is-shallow-repository)" = true ]; then depth=(--depth=1); fi
  repo_git fetch --quiet --no-tags ${depth[@]+"${depth[@]}"} origin "$ref" || die "Could not fetch the base commit $ref."
  sha="$(repo_git rev-parse FETCH_HEAD)"
fi

# Compare with the point where the change branched off, when the clone has that history.
sha="$(repo_git merge-base "$sha" HEAD 2>/dev/null || echo "$sha")"
[ "$sha" != "$(repo_git rev-parse HEAD)" ] || die "The base ($ref) already contains the checked-out commit, so there is nothing to compare."

repo_git worktree add --quiet --detach "$base" "$sha"
trap 'repo_git worktree remove --force "$base" >/dev/null 2>&1 || true' EXIT

# --- Build the base database ---------------------------------------------
echo "::group::Build the base database (${sha:0:7})"
if [ -n "$INPUT_SETUP_COMMAND" ]; then
  (cd "$base" && PATH="$bin:$PATH" DATABASE_URL="$SQLREGRESS_DSN" bash -euo pipefail -c "$INPUT_SETUP_COMMAND") \
    || die "setup-command failed."
  "$bin/sqlregress" prepare || die "Could not analyze the base database."
else
  args=(--migrations "$base/$INPUT_MIGRATIONS")
  if [ -n "$INPUT_SEED" ]; then
    # Prefer the base branch's seed: it matches the base schema.
    if [ -f "$base/$INPUT_SEED" ]; then
      args+=(--seed "$base/$INPUT_SEED")
    elif [ -z "$(find "$base/$INPUT_MIGRATIONS" -name '*.sql' -print -quit 2>/dev/null)" ]; then
      echo "::warning title=SQL plan check::The base branch has no migrations yet, so there is nothing to load data into or compare with. The next pull request gets a full check."
    else
      hint=" The base branch has no $INPUT_SEED, so this pull request's copy was used; if it needs tables that this pull request adds, merge the seed file first."
      args+=(--seed "$INPUT_SEED")
    fi
  fi
  "$bin/sqlregress" prepare "${args[@]}" || die "Could not build the base database (it must start empty). See the log above.${hint:-}"
fi
echo "::endgroup::"

# --- Compare plans -------------------------------------------------------
args=(--base "$base" --head . --migrations "$INPUT_MIGRATIONS" --queries "$INPUT_QUERIES"
      --model "${INPUT_MODEL:-$GITHUB_ACTION_PATH/models/model.pkl}"
      --ratio "$INPUT_RATIO" --min-delta-ms "$INPUT_MIN_DELTA_MS" --report "$report" --json "$json")
if [ "$INPUT_VERIFY" = true ]; then args+=(--verify); fi
status=0
"$bin/sqlregress" check "${args[@]}" || status=$?
[ -f "$json" ] || die "The check did not finish. See the log above."

regressions="$("$bin/python" -c 'import json, sys; r = json.load(open(sys.argv[1]))["regressions"]; print("" if r is None else r)' "$json")"
{ echo "regressions=$regressions"; echo "report=$report"; echo "json=$json"; } >> "$GITHUB_OUTPUT"
cat "$report" >> "$GITHUB_STEP_SUMMARY"

if [ "$INPUT_COMMENT" = true ] && [ -n "${PR_NUMBER:-}" ]; then
  GITHUB_TOKEN="$token" "$bin/sqlregress" comment --repo "$GITHUB_REPOSITORY" --pr "$PR_NUMBER" --report "$report" --key "$INPUT_QUERIES" \
    || echo "::warning title=SQL plan check::Could not comment on the pull request. The job needs 'pull-requests: write'; pull requests from forks never get it. The report is in the job summary."
fi

if [ "$status" -ne 0 ]; then
  message="The check could not evaluate this change. See the report."
elif [ "$regressions" -gt 0 ]; then
  message="$regressions likely regression(s). See the report."
else
  exit 0
fi
[ "$INPUT_FAIL_ON_REGRESSION" != true ] || die "$message"
echo "::warning title=SQL plan check::$message"
