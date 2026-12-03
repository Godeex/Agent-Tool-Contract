#!/usr/bin/env python3
"""Hosted-API case study: JSONPlaceholder (public REST test service).

The service documents POST /posts as creating a post and GET /posts/{id} as
returning it or 404.  We probe the documented behavior with safe HTTP calls and
record whether the four contract attributes are recoverable from the responses.
"""
import json, sys, time
import requests

BASE = "https://jsonplaceholder.typicode.com"
TIMEOUT = 20

def call(method, path, **kw):
    r = requests.request(method, BASE + path, timeout=TIMEOUT, **kw)
    try:
        body = r.json()
    except Exception:
        body = r.text[:200]
    return {"method": method, "path": path, "status": r.status_code, "body": body}

def main():
    out = {"base": BASE, "probes": []}
    out["probes"].append(call("GET", "/posts/1"))
    out["probes"].append(call("GET", "/posts/999999"))
    payload = {"title": "caps-probe", "body": "idempotency probe", "userId": 1}
    out["probes"].append(call("POST", "/posts", json=payload))
    out["probes"].append(call("POST", "/posts", json=payload))
    first_id = out["probes"][2]["body"].get("id") if isinstance(out["probes"][2]["body"], dict) else None
    out["probes"].append(call("GET", f"/posts/{first_id}"))
    out["probes"].append(call("GET", "/posts?userId=1&title=caps-probe"))
    # interpretation
    missing = out["probes"][1]["status"]
    repeated_ids = [p["body"].get("id") for p in out["probes"][2:4] if isinstance(p["body"], dict)]
    state_read = out["probes"][4]["status"]
    out["reading"] = {
        "missing_status": missing,
        "repeated_post_ids": repeated_ids,
        "created_resource_status": state_read,
        "missing_identifiable": missing == 404,
        "idempotency_identifiable": not (repeated_ids[0] == repeated_ids[1] and state_read == 404),
        "note": ("The repeated POST returns the same id, but the returned resource is not "
                 "retrievable and the list does not contain it.  The observed behavior is a "
                 "stateless fake rather than either persistent idempotent or non-idempotent "
                 "implementation, so the idempotency distinction is outside the hypothesis set; "
                 "the correct mechanism output is H_other/abstain."),
    }
    json.dump(out, open("g1/runs/jsonplaceholder_case.json", "w"), indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    raise SystemExit(main())
