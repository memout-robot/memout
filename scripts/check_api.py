"""Probe the hosted model endpoint: reachable, authenticated, and which models.

    python scripts/check_api.py

Loads ~/.config/robomem/env and never prints the key value.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.core.model import provider  # noqa: E402
from robomem.core.runtime import load_env_file  # noqa: E402

BASE_URL = ""
KEY_ENV = ""


def call(path: str, body: dict | None = None, timeout: float = 60.0):
    key = os.environ.get(KEY_ENV, "")
    if not key:
        raise SystemExit(f"${KEY_ENV} is unset; see docs/SECRETS.md")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def main() -> None:
    global BASE_URL, KEY_ENV

    load_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="auto",
                    help="hosted endpoint: auto, openrouter, or abaka")
    args = ap.parse_args()
    settings = provider(args.provider)
    BASE_URL, KEY_ENV = settings["base_url"], settings["key_env"]

    print(f"base_url={BASE_URL}  key from ${KEY_ENV} (length only: "
          f"{len(os.environ.get(KEY_ENV, ''))})")
    try:
        status, data = call("/models")
        ids = [m.get("id") for m in data.get("data", [])]
        print(f"GET /models -> {status}, {len(ids)} models")
        for i in ids[:60]:
            print(f"  {i}")
        if len(ids) > 60:
            print(f"  ... and {len(ids) - 60} more")
    except urllib.error.HTTPError as e:
        print(f"GET /models -> HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    except Exception as e:                        # noqa: BLE001
        print(f"GET /models -> {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
