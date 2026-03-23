import os
import gzip
import json
from typing import List, Dict, Any


class JSONLShardWriter:
    def __init__(self, out_dir: str, shard_rows: int = 200_000):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.shard_rows = shard_rows
        self.rows: List[Dict[str, Any]] = []
        self.shard_idx = 0

    def write_rows(self, rows: List[Dict[str, Any]]):
        if not rows:
            return
        self.rows.extend(rows)
        if len(self.rows) >= self.shard_rows:
            self._flush()

    def _encode(self, row: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in row.items():
            if isinstance(v, (bytes, bytearray)):
                out[k] = {"__b64__": True, "data": v.hex()}  # hex to avoid b64 dep
            else:
                out[k] = v
        return out

    def _flush(self):
        if not self.rows:
            return
        fname = os.path.join(self.out_dir, f"shard-{self.shard_idx:05d}.jsonl.gz")
        with gzip.open(fname, "wt", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(self._encode(r), ensure_ascii=False, separators=(",", ":")))
                f.write("\n")
        self.rows.clear()
        self.shard_idx += 1

    def close(self):
        self._flush()
