#!/usr/bin/env bash
# make clean-check: does the repository rebuild from its own files?
#
# 1. Copies the non-ignored files (`git ls-files -co --exclude-standard`) to a fresh temp dir.
# 2. Symlinks data/raw to the original data/raw (the 190 MB of md5-verified downloads; read, never written).
# 3. Runs `make all` there with the same PYTHON, logging to <tmp>/make-all.log.
# 4. Reports the elapsed time and the final status, checks that the original data/raw is unchanged, and
#    compares the regenerated reports/metrics/*.json with the original ones (informational).
#
# It never runs `git clean` and never writes into the original tree. The temp dir is kept for inspection.
#
# Environment: PYTHON (interpreter, default: python3), MAKE (default: make), CLEAN_CHECK_TARGET (default: all),
#              CLEAN_CHECK_TMPDIR (parent of the temp dir, default: $TMPDIR or /tmp).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python3}"
MAKE_BIN="${MAKE:-make}"
TARGET="${CLEAN_CHECK_TARGET:-all}"
PARENT="${CLEAN_CHECK_TMPDIR:-${TMPDIR:-/tmp}}"

say() { printf '[clean-check] %s\n' "$*"; }
die() { say "error: $*" >&2; exit 2; }

command -v git >/dev/null || die "git not found"
git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$ROOT is not a git work tree (run git init)"
[ -d "$ROOT/data/raw" ] || die "$ROOT/data/raw does not exist (run 'make data' first)"

WORK="$(mktemp -d "${PARENT%/}/fraudrt-clean-check.XXXXXX")"
WORK="$(cd "$WORK" && pwd -P)"
COPY="$WORK/fraud_detection"
LOG="$WORK/make-$TARGET.log"
case "$COPY/" in "$ROOT"/*) die "the temp dir $COPY is inside the original tree" ;; esac
mkdir -p "$COPY"

say "original: $ROOT"
say "copy:     $COPY"
say "PYTHON:   $PYTHON"

# 1. the non-ignored files (tracked + untracked, minus .gitignore); a tracked file deleted from disk is skipped
LIST="$WORK/files.txt"
(cd "$ROOT" && git ls-files -co --exclude-standard -z) |
  while IFS= read -r -d '' f; do [ -e "$ROOT/$f" ] || [ -L "$ROOT/$f" ] && printf '%s\0' "$f"; done > "$LIST"
N_FILES="$(tr -cd '\0' < "$LIST" | wc -c | tr -d ' ')"
[ "$N_FILES" -gt 0 ] || die "git ls-files listed no files"
(cd "$ROOT" && tar --null -T "$LIST" -cf -) | (cd "$COPY" && tar -xf -)
say "copied $N_FILES files ($(du -sh "$COPY" | cut -f1))"
for d in data/raw data/processed models var; do
  [ ! -e "$COPY/$d" ] || die "$d was copied: it should be git-ignored"
done

# 2. link the raw downloads; fingerprint them to prove they are untouched afterwards
mkdir -p "$COPY/data"
ln -s "$ROOT/data/raw" "$COPY/data/raw"
# name, size and mtime of every raw file. GNU stat is tried first: BSD stat rejects -c, whereas GNU `stat -f` means
# "file system status" and would print the disk's free space, which changes during the run.
if stat -c '%n' / >/dev/null 2>&1; then STAT_ARGS=(-c '%n %s %Y'); else STAT_ARGS=(-f '%N %z %m'); fi
fingerprint() { (cd "$ROOT/data/raw" && find . -type f -exec stat "${STAT_ARGS[@]}" {} +) | LC_ALL=C sort; }
RAW_BEFORE="$(fingerprint)"
touch "$WORK/.started"

# 3. make all in the copy: a fresh make (no inherited MAKEFLAGS), the copy's code (Makefile sets PYTHONPATH)
say "running '$MAKE_BIN $TARGET' in the copy; log: $LOG"
START="$(date +%s)"
set +e
(
  cd "$COPY" &&
    env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL -u PYTHONPATH -u FRAUDRT_ROOT \
      "$MAKE_BIN" "$TARGET" PYTHON="$PYTHON"
) 2>&1 | tee "$LOG"
STATUS="${PIPESTATUS[0]}"
set -e
ELAPSED=$(( $(date +%s) - START ))

# 4. checks and report
RAW_OK=1
[ "$(fingerprint)" = "$RAW_BEFORE" ] || RAW_OK=0
CHANGED_ORIG="$(cd "$ROOT" && find . -path ./.git -prune -o -type f -newer "$WORK/.started" -print 2>/dev/null | head -20)"

echo
say "metrics regenerated in the copy vs the original (timings, paths and run-specific fields ignored):"
"$PYTHON" -I "$ROOT/scripts/compare_metrics.py" "$ROOT/reports/metrics" "$COPY/reports/metrics" || true

echo
say "copied files that differ after '$TARGET' (notebooks and reports are expected to):"
(cd "$COPY" && while IFS= read -r -d '' f; do
   cmp -s "$ROOT/$f" "$COPY/$f" || echo "  $f"
 done < "$LIST") | head -60

echo
say "temp dir kept for inspection: $WORK  (remove with: rm -rf '$WORK')"
say "log: $LOG"
if [ "$RAW_OK" = 1 ]; then say "original data/raw unchanged"; else say "ERROR: the original data/raw changed during the run"; fi
if [ -n "$CHANGED_ORIG" ]; then
  say "note: files in the original tree modified during the run (clean-check only writes under $WORK, so"
  say "      another process changed these):"
  printf '%s\n' "$CHANGED_ORIG" | sed 's/^/    /'
fi
printf '[clean-check] elapsed %dm%02ds; make %s exit status %s\n' $((ELAPSED / 60)) $((ELAPSED % 60)) "$TARGET" "$STATUS"
if [ "$STATUS" -eq 0 ] && [ "$RAW_OK" = 1 ]; then
  say "PASS"
  exit 0
fi
say "FAIL"
exit 1
