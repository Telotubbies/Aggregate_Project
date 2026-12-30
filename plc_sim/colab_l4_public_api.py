"""Colab Public API (colaboratory.googleapis.com/v1beta) L4 GPU Provisioner.

Implements the Issue #282 / PR #260 workaround: uses `google-colab-cli`'s own
authenticated OAuth2 session to call `POST /v1beta/runtimes` + `operations:wait`
(avoiding the 30s GFE HTTP 503 timeout on legacy `POST /tun/m/assign`), then
registers the ready L4 VM in `~/.config/colab-cli/sessions.json` so standard
`colab exec`, `colab upload`, `colab download`, `colab ssh`, `colab stop` work.

Usage inside WSL using `colab`'s own Python interpreter:
  python colab_l4_public_api.py --project <GCP_PROJECT_ID> specs
  python colab_l4_public_api.py --project <GCP_PROJECT_ID> list
  python colab_l4_public_api.py --project <GCP_PROJECT_ID> new L4 lingbot-l4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

from colab_cli.common import state
from colab_cli.state import SessionState

API = "https://colaboratory.googleapis.com/v1beta/"
WAIT_S = 240


def _ensure_client() -> None:
    if getattr(state, "client", None) is None:
        from colab_cli.client import Client
        state.client = Client()
    if getattr(state, "store", None) is None:
        from colab_cli.state import SessionStore
        state.store = SessionStore()


def call(project_id: str, method: str, path: str, timeout: int = 60, **kw) -> dict:
    headers = dict(kw.pop("headers", {}))
    if project_id:
        headers["x-goog-user-project"] = project_id
    r = state.client.session.request(method, API + path, headers=headers, timeout=timeout, **kw)
    try:
        body = r.json()
    except ValueError:
        body = {}
    if not r.ok:
        e = body.get("error", {})
        raise RuntimeError(f"HTTP {r.status_code} {e.get('status', '')}: {e.get('message', '')[:450]}")
    return body


def delete_runtime(project_id: str, rid: str) -> None:
    try:
        call(project_id, "DELETE", f"runtimes/{rid}", params={"allowMissing": "true"})
    except Exception as exc:
        print(f"[Warn] Could not delete {rid}: {exc}", file=sys.stderr)


def cmd_specs(project_id: str) -> int:
    data = call(project_id, "GET", "runtimespecs")
    for s in data.get("runtimeSpecs", []):
        flag = "YES" if s.get("eligible") else "NO "
        print(f"{flag}  {json.dumps(s['key'])}")
    return 0


def cmd_list(project_id: str) -> int:
    data = call(project_id, "GET", "runtimes")
    runtimes = data.get("runtimes", [])
    if not runtimes:
        print("No active Public API runtimes.")
    for r in runtimes:
        print(r.get("name"), json.dumps(r.get("runtimeSpec")), sorted(r.get("connectionInfo", {})))
    return 0


def cmd_new(project_id: str, gpu: str, name: str) -> int:
    specs = [
        s for s in call(project_id, "GET", "runtimespecs").get("runtimeSpecs", [])
        if s.get("key", {}).get("accelerator") == gpu and s.get("eligible")
    ]
    if not specs:
        print(f"Account is not eligible for {gpu} via Public API.")
        return 1
    key = sorted((s["key"] for s in specs), key=lambda k: k.get("shape") != "SHAPE_STANDARD")[0]
    rid = "cli-" + uuid.uuid4().hex[:12]
    t0 = time.time()
    print(f"[PublicAPI] Requesting {gpu} ({rid}) using project={project_id or '(default)'}...", flush=True)
    try:
        op = call(
            project_id,
            "POST",
            "runtimes",
            params={"runtimeId": rid, "requestId": str(uuid.uuid4())},
            json={"runtimeSpec": key},
        )
        while not op.get("done"):
            if time.time() - t0 > WAIT_S:
                raise RuntimeError("Timed out waiting for runtime operation")
            t = time.time()
            op = call(project_id, "GET", op["name"] + ":wait", params={"timeout": "30s"})
            if not op.get("done") and time.time() - t < 5:
                time.sleep(5)
        if "error" in op:
            e = op["error"]
            why = [d.get("reason") for d in e.get("details", []) if d.get("reason")]
            print("Colab error:", ", ".join(why) or e.get("message", "")[:350])
            delete_runtime(project_id, rid)
            return 3 if "NO_RUNTIMES" in why else 1

        url = call(project_id, "GET", f"runtimes/{rid}")["connectionInfo"]["url"].rstrip("/")
        for _ in range(8):
            for a in state.client._list_assignments_tunnel():
                p = a.runtime_proxy_info
                if p and p.url.rstrip("/") == url:
                    state.store.add(
                        SessionState(
                            name=name,
                            token=p.token,
                            url=p.url,
                            endpoint=a.endpoint,
                            token_expires_at=p.expires_at(),
                            variant="GPU",
                            accelerator=a.accelerator.value,
                            machine_shape=a.machine_shape.name,
                        )
                    )
                    print(f"[PublicAPI] {a.accelerator.value} session '{name}' ready in {time.time() - t0:.1f}s!")
                    return 0
            time.sleep(3)
        raise RuntimeError("Runtime started on backend, but could not match tunnel assignment.")
    except BaseException as exc:
        print(f"[PublicAPI] Failed: {exc}")
        delete_runtime(project_id, rid)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Provision Colab L4 via Public API (Issue #282 / PR #260)")
    ap.add_argument("--project", default=os.environ.get("COLAB_GCP_PROJECT", ""), help="GCP Project ID with colaboratory.googleapis.com enabled")
    ap.add_argument("action", choices=("specs", "list", "new"))
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()

    _ensure_client()
    if ns.action == "specs":
        return cmd_specs(ns.project)
    if ns.action == "list":
        return cmd_list(ns.project)
    if len(ns.args) != 2:
        ap.error("Usage: new <GPU> <SESSION_NAME>")
    return cmd_new(ns.project, ns.args[0], ns.args[1])


if __name__ == "__main__":
    raise SystemExit(main())
