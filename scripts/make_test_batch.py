"""Make a small self-test batch (like the grader's) from YOUR OWN train.txt.
Usage: python scripts/make_test_batch.py train.txt data/batch_test01.csv [rows]"""
import random, sys
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
rows = random.Random(42).sample(ids, n)
with open(sys.argv[2], "w") as f:
    f.write("image_id,label\n")
    f.writelines(f"{i},{i.split('/')[0]}\n" for i in rows)
print(f"wrote {n} rows to {sys.argv[2]}")
