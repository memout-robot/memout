"""Can a compute node reach a model API?

This decides the architecture. If GPU nodes have no outbound network, the model
cannot be called from inside the simulator job, and the loop has to stay split:
the job on the GPU writing observations to disk, the policy calling the API from
a node that does have network. swingx_session.py already works that way.

    sbatch scripts/run_gpu.sbatch scripts/check_network.py
"""

from __future__ import annotations

import os
import socket
import urllib.request

HOSTS = [("api.openai.com", 443), ("api.anthropic.com", 443), ("pypi.org", 443)]


def main() -> None:
    proxies = {k: v for k, v in os.environ.items() if "proxy" in k.lower()}
    print(f"proxy env: {proxies or 'none'}")
    for host, port in HOSTS:
        try:
            socket.create_connection((host, port), timeout=8).close()
            print(f"  TCP  {host}:{port}  OK")
        except Exception as e:                    # noqa: BLE001 - reporting reachability
            print(f"  TCP  {host}:{port}  FAIL {type(e).__name__}: {e}")
    try:
        with urllib.request.urlopen("https://pypi.org/simple/", timeout=10) as r:
            print(f"  HTTPS GET pypi  OK {r.status}")
    except Exception as e:                        # noqa: BLE001
        print(f"  HTTPS GET pypi  FAIL {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
