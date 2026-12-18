#!/usr/bin/env bash
set -e
for f in fig*.plt; do
  gnuplot "$f"
  eps="${f%.plt}.eps"
  epstopdf "$eps"
done
