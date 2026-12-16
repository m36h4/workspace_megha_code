#!/usr/bin/env python3
"""Compare the operators and architecture of ONNX models against a reference model.

Use a model that runs on the target hardware as the reference and compare the
failing models against it. The report lists everything that differs: graph
inputs/outputs and opset, operator types, tensor ranks, operator attributes,
hardware-rule violations, convolution layers, and the layer sequence.

    python compare_onnx_models.py --ref exp_2.onnx exp_2_16.onnx exp_2_17.onnx --out compare_report

Output (in --out):
    report.md               full comparison
    conv_layers_<model>.csv convolution layers of each model
    nodes_<model>.csv       every node with its attributes and output shape
"""
import argparse
import collections
import csv
import difflib
import os

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

# Operators the target hardware does not accept (edit as needed).
FORBIDDEN_OPS = {"HardSwish", "HardSigmoid", "NonMaxSuppression", "MatMul", "Gemm", "Einsum",
                 "Loop", "If", "Scan", "TopK", "NonZero", "Where", "ScatterND", "GatherND"}
MAX_RANK = 4                      # tensors with more dimensions are reported
CHANNEL_MULTIPLES = (16, 32)      # channel alignment reported for convolutions
SHAPE_OPS = {"Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze", "Split", "Slice",
             "Concat", "Gather", "Expand", "Tile", "Shape"}


# ----------------------------------------------------------------------------- loading
def load(path):
    model = onnx.load(path)       # external data next to the file is loaded too
    try:
        model = shape_inference.infer_shapes(model, strict_mode=False)
    except Exception as exc:      # keep going without shapes
        print(f"[{os.path.basename(path)}] shape inference failed: {exc}")
    return model


def dims(vi):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in t.shape.dim]


def value_shapes(model):
    g = model.graph
    shapes = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        shapes[vi.name] = dims(vi)
    for init in g.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def attr_dict(node):
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        elif isinstance(v, onnx.TensorProto):
            arr = numpy_helper.to_array(v)
            v = arr.tolist() if arr.size <= 16 else f"tensor{list(arr.shape)}"
        elif isinstance(v, (list, tuple)):
            v = list(v)
        out[a.name] = v
    return out


def const_values(model):
    """Initializers and Constant node outputs as numpy arrays (for Reshape targets etc.)."""
    vals = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    vals[n.output[0]] = numpy_helper.to_array(a.t)
    return vals


# ----------------------------------------------------------------------------- analysis
class ModelInfo:
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.model = load(path)
        g = self.model.graph
        self.shapes = value_shapes(self.model)
        self.consts = const_values(self.model)
        self.init_names = {i.name for i in g.initializer}
        self.nodes = [n for n in g.node if n.op_type != "Constant"]
        self.opset = {o.domain or "ai.onnx": o.version for o in self.model.opset_import}
        self.params = int(sum(np.prod(i.dims) for i in g.initializer if len(i.dims) > 0))
        self.size_mb = os.path.getsize(self.path) / 1e6
        self.inputs = [(i.name, dims(i)) for i in g.input if i.name not in self.init_names]
        self.outputs = [(o.name, dims(o)) for o in g.output]
        self.op_counts = collections.Counter(n.op_type for n in self.nodes)

    def out_shape(self, node):
        return self.shapes.get(node.output[0]) if node.output else None

    def node_rows(self):
        rows = []
        for i, n in enumerate(self.nodes):
            shp = self.out_shape(n)
            rows.append({"index": i, "op": n.op_type, "name": n.name,
                         "out_shape": shp, "rank": len(shp) if shp else "",
                         "attrs": attr_dict(n)})
        return rows

    def rank_by_op(self):
        """op -> Counter(rank of output tensor)"""
        res = collections.defaultdict(collections.Counter)
        for n in self.nodes:
            shp = self.out_shape(n)
            res[n.op_type][len(shp) if shp is not None else "?"] += 1
        return res

    def convs(self):
        rows = []
        for n in self.nodes:
            if n.op_type not in ("Conv", "ConvTranspose"):
                continue
            a = attr_dict(n)
            w = self.shapes.get(n.input[1]) or []
            group = a.get("group", 1)
            out_c = w[0] if w else "?"
            in_c = (w[1] * group) if len(w) > 1 and isinstance(w[1], int) else "?"
            k = a.get("kernel_shape", w[2:] if len(w) > 2 else "?")
            rows.append({"name": n.name, "in_ch": in_c, "out_ch": out_c, "kernel": k,
                         "stride": a.get("strides", [1, 1]), "group": group,
                         "depthwise": group > 1 and group == in_c,
                         "out_shape": self.out_shape(n)})
        return rows

    def hw_issues(self):
        issues = []
        for n in self.nodes:
            shp = self.out_shape(n)
            a = attr_dict(n)
            if n.op_type in FORBIDDEN_OPS:
                issues.append((n.op_type, n.name, "forbidden operator"))
            if shp and len(shp) > MAX_RANK:
                issues.append((n.op_type, n.name, f"output rank {len(shp)} > {MAX_RANK}: {shp}"))
            if shp and any(isinstance(d, str) for d in shp):
                issues.append((n.op_type, n.name, f"dynamic dimension in output {shp}"))
            if n.op_type == "Reshape" and len(n.input) > 1 and n.input[1] not in self.consts:
                issues.append((n.op_type, n.name, "Reshape target shape is computed at run time"))
            if n.op_type == "Reshape" and n.input[1] in self.consts:
                tgt = self.consts[n.input[1]].tolist()
                if len(tgt) > MAX_RANK:
                    issues.append((n.op_type, n.name, f"Reshape to rank {len(tgt)}: {tgt}"))
            if n.op_type == "Transpose" and len(a.get("perm", [])) > MAX_RANK:
                issues.append((n.op_type, n.name, f"Transpose with perm {a['perm']}"))
            if n.op_type == "Softmax" and shp and a.get("axis", -1) not in (-1, len(shp) - 1):
                issues.append((n.op_type, n.name, f"Softmax over axis {a.get('axis')} of {shp}"))
        for name, shp in self.inputs + self.outputs:
            if shp and any(isinstance(d, str) for d in shp):
                issues.append(("graph", name, f"dynamic dimension {shp}"))
        return issues

    def signature(self):
        """One line per node, used to align the layer sequence of two models."""
        sig = []
        for n in self.nodes:
            a = attr_dict(n)
            keep = {k: a[k] for k in ("kernel_shape", "strides", "group", "perm", "axis", "mode") if k in a}
            shp = self.out_shape(n)
            sig.append(f"{n.op_type} {keep if keep else ''} -> {shp}".replace("  ", " "))
        return sig


# ----------------------------------------------------------------------------- report helpers
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def align(ch):
    if not isinstance(ch, int):
        return "?"
    for m in sorted(CHANNEL_MULTIPLES, reverse=True):
        if ch % m == 0:
            return f"x{m}"
    return "no"


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="reference ONNX (a model that runs on the hardware)")
    p.add_argument("models", nargs="+", help="ONNX models to compare against the reference")
    p.add_argument("--out", default="compare_report", help="output folder")
    p.add_argument("--max-diff-lines", type=int, default=120, help="layer-sequence diff lines per model")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ref = ModelInfo(a.ref)
    others = [ModelInfo(m) for m in a.models]
    allm = [ref] + others
    L = [f"# ONNX model comparison\n\nReference: **{ref.name}**\n"]

    # 1. overview
    L.append("## 1. Overview\n")
    L.append(md_table(["Item"] + [m.name for m in allm], [
        ["Opset"] + [", ".join(f"{k}:{v}" for k, v in m.opset.items()) for m in allm],
        ["IR version"] + [m.model.ir_version for m in allm],
        ["Producer"] + [f"{m.model.producer_name} {m.model.producer_version}" for m in allm],
        ["File size (MB)"] + [f"{m.size_mb:.2f}" for m in allm],
        ["Parameters"] + [f"{m.params / 1e6:.3f}M" for m in allm],
        ["Nodes"] + [len(m.nodes) for m in allm],
        ["Inputs"] + ["<br>".join(f"{n} {s}" for n, s in m.inputs) for m in allm],
        ["Outputs"] + ["<br>".join(f"{n} {s}" for n, s in m.outputs) for m in allm],
    ]) + "\n")

    # 2. operator counts
    L.append("## 2. Operator types\n")
    ops = sorted(set().union(*[m.op_counts for m in allm]))
    rows = []
    for op in ops:
        counts = [m.op_counts.get(op, 0) for m in allm]
        flags = []
        if counts[0] == 0 and any(counts[1:]):
            flags.append("**not in reference**")
        if counts[0] and not all(counts[1:]):
            flags.append("missing in some models")
        if op in FORBIDDEN_OPS:
            flags.append("**forbidden**")
        rows.append([op] + counts + [", ".join(flags)])
    L.append(md_table(["Op"] + [m.name for m in allm] + ["Note"], rows) + "\n")

    # 3. tensor ranks per operator
    L.append("## 3. Output tensor rank per operator\n")
    L.append("Higher-rank tensors (5D/6D) often appear in channel shuffle or box decoding "
             "and may not be supported by the hardware compiler.\n")
    rk = [m.rank_by_op() for m in allm]
    rows = []
    for op in ops:
        cells = []
        for r in rk:
            c = r.get(op)
            cells.append(", ".join(f"{k}D x{v}" for k, v in sorted(c.items(), key=lambda x: str(x[0]))) if c else "")
        if len(set(cells)) > 1 or any(f"{d}D" in "".join(cells) for d in range(MAX_RANK + 1, 9)):
            rows.append([op] + cells)
    L.append(md_table(["Op"] + [m.name for m in allm], rows) + "\n" if rows else "No differences.\n")

    # 4. attribute differences for shape operators
    L.append("## 4. Shape-operator attributes (Transpose perms, Reshape targets, Softmax axes, Split)\n")
    def shape_attrs(m):
        c = collections.Counter()
        for n in m.nodes:
            if n.op_type == "Transpose":
                c[f"Transpose perm={attr_dict(n).get('perm')}"] += 1
            elif n.op_type == "Reshape" and n.input[1] in m.consts:
                c[f"Reshape -> rank {len(m.consts[n.input[1]].tolist())}"] += 1
            elif n.op_type == "Softmax":
                c[f"Softmax axis={attr_dict(n).get('axis', -1)} on rank {len(m.out_shape(n) or [])}"] += 1
            elif n.op_type == "Split":
                c[f"Split axis={attr_dict(n).get('axis', 0)}"] += 1
            elif n.op_type == "Resize":
                ad = attr_dict(n)
                c[f"Resize mode={ad.get('mode')} coord={ad.get('coordinate_transformation_mode')}"] += 1
        return c
    sa = [shape_attrs(m) for m in allm]
    keys = sorted(set().union(*sa))
    rows = [[k] + [s.get(k, 0) for s in sa] for k in keys]
    L.append(md_table(["Pattern"] + [m.name for m in allm], rows) + "\n" if rows else "None.\n")

    # 5. hardware rule check
    L.append("## 5. Hardware rule check\n")
    L.append(f"Rules: forbidden ops {sorted(FORBIDDEN_OPS)}; tensor rank > {MAX_RANK}; dynamic dimensions; "
             "run-time Reshape targets; Softmax not on the last axis.\n")
    def kind(op, why):
        return f"{op}: {why.split(':')[0]}"
    ref_kinds = {kind(op, why) for op, _, why in ref.hw_issues()}
    L.append("Findings that also occur in the reference model are evidently supported by the hardware; "
             "the **new vs reference** lines are the likely causes of a failure.\n")
    for m in allm:
        iss = m.hw_issues()
        summary = collections.Counter(kind(op, why) for op, _, why in iss)
        if m is not ref:
            new = sorted(k for k in summary if k not in ref_kinds)
            L.append(f"**{m.name}, new vs reference:** " + ("; ".join(new) if new else "none") + "\n")
        L.append(f"### {m.name}: {len(iss)} finding(s)\n")
        if iss:
            L.append(md_table(["Finding", "Count"], sorted(summary.items())) + "\n")
            L.append("<details><summary>All findings</summary>\n\n"
                     + md_table(["Op", "Node", "Detail"], iss) + "\n\n</details>\n")

    # 6. convolutions
    L.append("## 6. Convolution layers\n")
    rows = []
    for m in allm:
        cv = m.convs()
        write_csv(os.path.join(a.out, f"conv_layers_{m.name}.csv"), cv)
        dw = sum(c["depthwise"] for c in cv)
        k_set = collections.Counter(str(c["kernel"]) for c in cv)
        unaligned = sum(1 for c in cv if align(c["out_ch"]) == "no")
        widths = sorted({c["out_ch"] for c in cv if isinstance(c["out_ch"], int)})
        rows.append([m.name, len(cv), dw, len(cv) - dw, dict(k_set), unaligned, widths])
    L.append(md_table(["Model", "Convs", "Depthwise", "Dense", "Kernels", "Out-ch not x16/x32", "Output channel widths"], rows) + "\n")

    # 7. layer sequence diff against the reference
    L.append("## 7. Layer sequence compared with the reference\n")
    L.append("Lines starting with `-` exist only in the reference, `+` only in the compared model.\n")
    rsig = ref.signature()
    for m in others:
        sig = m.signature()
        sm = difflib.SequenceMatcher(a=rsig, b=sig, autojunk=False)
        L.append(f"### {m.name} (similarity {sm.ratio():.2f})\n")
        diff = [d for d in difflib.unified_diff(rsig, sig, ref.name, m.name, n=1, lineterm="")]
        if not diff:
            L.append("Identical layer sequence.\n")
            continue
        first = next((op for op in sm.get_opcodes() if op[0] != "equal"), None)
        if first:
            L.append(f"First difference at reference node {first[1]} / model node {first[3]}.\n")
        shown = diff[:a.max_diff_lines]
        L.append("```diff\n" + "\n".join(shown) + ("\n... (truncated)" if len(diff) > len(shown) else "") + "\n```\n")

    for m in allm:
        rows = m.node_rows()
        for r in rows:
            r["attrs"] = str(r["attrs"])
        write_csv(os.path.join(a.out, f"nodes_{m.name}.csv"), rows)

    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(L))
    print(f"report: {os.path.join(a.out, 'report.md')}")
    for m in allm:
        print(f"  {m.name}: {len(m.nodes)} nodes, {m.params / 1e6:.3f}M params, "
              f"{len(m.hw_issues())} hardware-rule finding(s)")
    ref_ops = set(ref.op_counts)
    for m in others:
        new_ops = sorted(set(m.op_counts) - ref_ops)
        print(f"  {m.name}: operators not in the reference: {new_ops if new_ops else 'none'}")


if __name__ == "__main__":
    main()
