#!/usr/bin/env bash
# Helper Jenkins job: download only Food-101's meta/ split files (a few MB, not the images),
# rebuild MY split with split.py, and print a self-test batch built from MY train.txt.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
case "${KAGGLE_KEY:-}" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY";; esac
D="$WORKSPACE/.food"
rm -rf "$D" && mkdir -p "$D/meta"
for f in classes.txt train.txt test.txt; do
  kaggle datasets download dansbecker/food-101 -f "food-101/food-101/meta/$f" -p "$D/meta" --force
  if [ -f "$D/meta/$f.zip" ]; then
    python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$D/meta/$f.zip" "$D/meta"
    rm -f "$D/meta/$f.zip"
  fi
done
# kaggle may keep the dataset's folder layout: find the folder that holds meta/classes.txt
FOOD=$(dirname "$(dirname "$(find "$D" -name classes.txt | head -n 1)")")
echo "food-101 meta found under: $FOOD"; ls -la "$FOOD/meta"
python3 split.py config/FA23-BCS-140.json "$FOOD" "$D"
python3 scripts/make_test_batch.py "$D/train.txt" "$D/batch_test01.csv" "${ROWS:-300}"
echo "=====CSV-BEGIN====="
cat "$D/batch_test01.csv"
echo "=====CSV-END====="
