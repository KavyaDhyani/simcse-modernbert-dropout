#!/usr/bin/env bash
# Restore the SimCSE data into a SimCSE code folder and verify checksums.
# Usage: bash data/unpack.sh <path-to-simcse-code-dir>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:?usage: bash data/unpack.sh <path-to-simcse-code-dir>}"

mkdir -p "$TARGET/data" "$TARGET/SentEval/data/downstream"

gunzip -c "$HERE/wiki1m_for_simcse.txt.gz" > "$TARGET/data/wiki1m_for_simcse.txt"
gunzip -c "$HERE/nli_for_simcse.csv.gz" > "$TARGET/data/nli_for_simcse.csv"
gunzip -c "$HERE/senteval.tar.gz" > "$TARGET/SentEval/data/downstream/senteval.tar"

(cd "$TARGET/data" && grep -E 'wiki1m_for_simcse.txt|nli_for_simcse.csv' "$HERE/SHA256SUMS" | sha256sum -c -)
(cd "$TARGET/SentEval/data/downstream" \
  && grep 'senteval.tar' "$HERE/SHA256SUMS" | sha256sum -c - \
  && tar -xf senteval.tar \
  && rm senteval.tar)

echo "Data restored into $TARGET (data/ and SentEval/data/downstream/)."
