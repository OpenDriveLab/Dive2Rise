"""Pack the walk motion database (walk_db.json + walk_db.bin) into the walk policy ONNX file.

  python web_demo/tools/pack_walk_db.py --onnx public/assets/walk.onnx --db public/assets/walk_db \
      --out /tmp/walk_packed.onnx

The packed model keeps the policy unchanged (inputs rep_state / content / root_quat / target_quat, output `action`)
and adds one constant output per database array, `walkdb_<name>`, plus `walkdb_meta_json` (the JSON header as
UTF-8 bytes, without offsets). The page reads them once at start-up (`assets.js: dbFromSession`) and afterwards
fetches only `action`, so the per-step cost is unchanged. With a packed walk.onnx no walk_db.* files are needed.

walk_db is built from LAFAN1 (non-commercial licence): only use the packed file where that licence allows it
(e.g. the non-commercial project page demo), not in the Apache-2.0 release assets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DT = {"float32": np.float32, "float16": np.float16, "int32": np.int32, "uint8": np.uint8}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--onnx", required=True)
  ap.add_argument("--db", required=True, help="path prefix of walk_db.json / walk_db.bin")
  ap.add_argument("--out", required=True)
  ap.add_argument("--check", action="store_true", help="verify with onnxruntime (policy output and every array)")
  a = ap.parse_args()

  m = onnx.load(a.onnx)
  meta = json.loads(Path(a.db + ".json").read_text())
  buf = Path(a.db + ".bin").read_bytes()
  arrays = {}
  for spec in meta["arrays"]:
    n = int(np.prod(spec["shape"]))
    arr = np.frombuffer(buf, DT[spec["dtype"]], n, spec["offset"]).reshape(spec["shape"])
    arrays[spec["name"]] = arr
  header = dict(meta, arrays=[{k: v for k, v in s.items() if k != "offset"} for s in meta["arrays"]])
  arrays["meta_json"] = np.frombuffer(json.dumps(header).encode(), np.uint8)

  g = m.graph
  for name, arr in arrays.items():
    init, out = f"walkdb_{name}__c", f"walkdb_{name}"
    g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), init))
    g.node.append(helper.make_node("Identity", [init], [out], name=f"walkdb_{name}_id"))
    elem = helper.np_dtype_to_tensor_dtype(arr.dtype)
    g.output.append(helper.make_tensor_value_info(out, elem, list(arr.shape)))
  m.metadata_props.append(onnx.StringStringEntryProto(key="walk_db", value="packed by pack_walk_db.py"))
  onnx.checker.check_model(m)
  onnx.save(m, a.out)
  print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.1f} MB, {len(arrays)} db outputs")

  if a.check:
    import onnxruntime as ort
    ref, pk = ort.InferenceSession(a.onnx), ort.InferenceSession(a.out)
    rng = np.random.default_rng(0)
    feeds = {i.name: rng.standard_normal([d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32)
             for i in ref.get_inputs()}
    d = np.abs(ref.run(["action"], feeds)[0] - pk.run(["action"], feeds)[0]).max()
    outs = pk.run([f"walkdb_{k}" for k in arrays], feeds)
    same = all(np.array_equal(o, arrays[k]) for o, k in zip(outs, arrays))
    print(f"check: action max diff {d:.2e}, db arrays identical: {same}")
    assert d == 0 and same


if __name__ == "__main__":
  main()
