"""
Stage 13 — merge competitor measurements into one table for the paper.

Speed-up = competitor median / in-run fastest LAT-FaceNAS control median (same session, same protocol).
Also reports: in-run control vs its Stage-11 median (session drift check), and, on the phone, the
re-exported control vs the original control (converter-version check) and GPU delegation status.

Usage:  python competitors/build_competitor_table.py
Writes: results/stage13_competitors/competitor_table.csv and competitor_table.md
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = PROJECT_ROOT / "results" / "stage13_competitors"
TARGETS = [("phone_gpu", "Phone-GPU"), ("phone_cpu", "Phone-CPU"), ("pc_cpu", "PC-CPU"), ("pc_cuda", "PC-CUDA")]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_target(key):
    d = BASE / key
    if key.startswith("pc"):
        path = d / "summary.csv"
        if not path.is_file():
            return None
        info = json.loads((BASE / f"competitors_{key}.json").read_text(encoding="utf-8"))
        roles = {e["name"]: e for e in info["entries"]}
        rows = []
        for r in read_csv(path):
            meta = roles.get(r["name"], {})
            rows.append({"name": r["name"], "role": meta.get("role", "candidate"),
                         "median_ms": float(r["exec_median_ms"]), "cv_pct": float(r["exec_cv_pct"]),
                         "stage11_median_ms": meta.get("stage11_median_ms"), "gpu": ""})
        prov = json.loads((d / "provenance.json").read_text(encoding="utf-8-sig"))
        return rows, prov, []
    path = d / "final.csv"
    if not path.is_file():
        return None
    man = json.loads((BASE / "phone_exports" / key / "manifest.json").read_text(encoding="utf-8"))
    meta = {c["name"]: c for c in man["candidates"]}
    rows = []
    for r in read_csv(path):
        m = meta.get(r["name"], {})
        gpu = ""
        if r.get("gpu_full_delegation"):
            gpu = ("full" if r["gpu_full_delegation"] == "True" else
                   f"partial {r.get('gpu_delegated_nodes')}/{r.get('gpu_total_nodes')} nodes, "
                   f"{r.get('gpu_partitions')} partitions")
        rows.append({"name": r["name"], "role": r["role"], "median_ms": float(r["median_ms"]),
                     "cv_pct": float(r["cv_pct"]), "stage11_median_ms": m.get("stage11_median_ms"), "gpu": gpu})
    excluded = []
    pf = d / "gpu_preflight.csv"
    if pf.is_file():
        excluded = [r for r in read_csv(pf) if r["status"] != "ok"]
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8-sig"))
    return rows, prov, excluded


def main():
    out_rows, md = [], ["# Stage 13 — competitors under the unified protocol", ""]
    for key, label in TARGETS:
        loaded = load_target(key)
        if loaded is None:
            md += [f"## {label}", "", "_not measured yet_", ""]
            continue
        rows, prov, excluded = loaded
        ctrl = [r for r in rows if r["role"] == "control_fastest"]
        if not ctrl:
            sys.exit(f"[!] {label}: no control_fastest row")
        c = ctrl[0]["median_ms"]
        anchor = prov.get("anchor", {})
        md += [f"## {label}", "",
               f"quality: {prov.get('measurement_quality')} | rounds: {prov.get('recorded_rounds', prov.get('config', {}).get('recorded_rounds'))} "
               f"| anchor CV: {anchor.get('cv_pct', 'see anchor.csv')}", "",
               "| Model | Role | Median (ms) | CV (%) | Competitor ÷ fastest control | GPU delegation |",
               "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r["median_ms"]):
            ratio = r["median_ms"] / c
            out_rows.append({"target": label, **r, "ratio_to_fastest_control": round(ratio, 4)})
            md.append(f"| {r['name']} | {r['role']} | {r['median_ms']:.3f} | {r['cv_pct']:.2f} | "
                      f"{ratio:.2f}× | {r['gpu']} |")
        for r in rows:
            if r["role"].startswith("control") and r.get("stage11_median_ms"):
                md.append(f"\nSession check — {r['name']}: in-run {r['median_ms']:.3f} ms vs Stage-11 "
                          f"{float(r['stage11_median_ms']):.3f} ms (ratio {r['median_ms'] / float(r['stage11_median_ms']):.3f})")
        news = [r for r in rows if r["role"].startswith("control_newconv")]
        for n in news:
            base = [r for r in rows if r["role"] == n["role"].replace("control_newconv", "control")]
            if base:
                md.append(f"Converter check — {n['name']}: {n['median_ms']:.3f} ms vs original export "
                          f"{base[0]['median_ms']:.3f} ms (ratio {n['median_ms'] / base[0]['median_ms']:.3f})")
        for e in excluded:
            out_rows.append({"target": label, "name": e["name"], "role": "competitor", "median_ms": "",
                             "cv_pct": "", "gpu": "did not run: " + e["error"], "ratio_to_fastest_control": ""})
            md.append(f"\n**{e['name']} did not run on the GPU delegate:** {e['error']}")
        md.append("")
    BASE.mkdir(parents=True, exist_ok=True)
    keys = ["target", "name", "role", "median_ms", "cv_pct", "ratio_to_fastest_control", "gpu", "stage11_median_ms"]
    with open(BASE / "competitor_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    (BASE / "competitor_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[saved] {BASE / 'competitor_table.csv'}\n[saved] {BASE / 'competitor_table.md'}")


if __name__ == "__main__":
    main()
