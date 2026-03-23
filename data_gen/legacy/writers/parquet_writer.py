import os
from typing import List, Dict, Any


class ParquetShardWriter:
    def __init__(self, out_dir: str, shard_rows: int = 100_000):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.shard_rows = shard_rows
        self.rows: List[Dict[str, Any]] = []
        self.shard_idx = 0
        self._pa = None
        self._pq = None
        self._schema = None

    def write_rows(self, rows: List[Dict[str, Any]]):
        if not rows:
            return
        self.rows.extend(rows)
        if len(self.rows) >= self.shard_rows:
            self._flush()

    def _flush(self):
        if not self.rows:
            return
        if self._pa is None or self._pq is None:
            try:
                import pyarrow as pa  # type: ignore
                import pyarrow.parquet as pq  # type: ignore
            except Exception as e:
                raise RuntimeError("pyarrow is required for Parquet output. Please install 'pyarrow'.") from e
            self._pa = pa
            self._pq = pq
            self._schema = self._pa.schema([
                ("problem_id", self._pa.string()),
                ("traj_id", self._pa.int32()),
                ("step_id", self._pa.int32()),
                ("action_name", self._pa.string()),
                ("action_params", self._pa.list_(self._pa.string())),
                ("state_t", self._pa.binary()),
                ("state_next", self._pa.binary()),
                ("valid_actions", self._pa.int32()),
                ("seed", self._pa.int64()),
            ])
        table = self._pa.Table.from_pylist(self.rows, schema=self._schema)
        fname = os.path.join(self.out_dir, f"shard-{self.shard_idx:05d}.parquet")
        self._pq.write_table(table, fname, compression="zstd")
        self.rows.clear()
        self.shard_idx += 1

    def close(self):
        self._flush()
