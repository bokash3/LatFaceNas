from __future__ import annotations
import hashlib, json

def canonicalize_arch(arch: dict) -> dict:
    return json.loads(json.dumps(arch, sort_keys=True, separators=(",", ":"), ensure_ascii=True))

def architecture_id(arch: dict) -> str:
    s = json.dumps(canonicalize_arch(arch), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
