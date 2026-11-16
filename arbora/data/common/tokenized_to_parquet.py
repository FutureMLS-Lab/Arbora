"""Training and eval files for targets whose answers are stored already tokenized (MiniMax-M3.1-Flash, GLM-5.3-Flash and
other targets served by the vLLM engine): rows {"id", "input_ids", "loss_mask"} in a JSONL file (prompt and answer token
ids; loss_mask 0 on the prompt, 1 on the answer) are written as Parquet. The trainer's loader reads a Parquet file with
these columns as tokenized rows; a JSONL file is read as conversations and rendered with the chat template again. The
last --eval rows become the eval file used during training and are left out of the training file.
usage: tokenized_to_parquet.py <rows.jsonl> <train.parquet> <eval.parquet> [--eval 30]
       then TRAIN_DATA=<train.parquet> EVAL_DATA=<eval.parquet> arbora/run.sh <target> path-scorer|experts ..."""
import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("rows"); ap.add_argument("train"); ap.add_argument("eval_out")
ap.add_argument("--eval", type=int, default=30)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.rows)]


def write(part, path):
    pq.write_table(pa.table({"id": [r["id"] for r in part], "input_ids": [r["input_ids"] for r in part],
                             "loss_mask": [r["loss_mask"] for r in part]}), path)


write(rows[:-a.eval], a.train)
write(rows[-a.eval:], a.eval_out)
print(len(rows) - a.eval, "train rows,", a.eval, "eval rows")
