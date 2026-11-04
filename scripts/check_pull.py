# SPDX-License-Identifier: MIT
"""Check that the pushed image is pullable WITHOUT credentials, the way the organizers pull it.

  python scripts/check_pull.py --digest sha256:<64 hex>
  python scripts/check_pull.py --tag v1            # resolves the tag and prints its digest

Uses an anonymous GHCR pull token only (never your saved docker login), then checks: the manifest
is readable by digest, it has a linux/amd64 image, the config carries the
qfbench2.interface_version="2.0" label and declares no Docker VOLUME (the Final refuses an image
that does, inherited from the base image included), and every layer blob is readable anonymously.
Standard library only, so it runs the same in PowerShell, macOS and Linux. Exit 0 = all good.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
INDEX_TYPES = {"application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A registry answers a blob request with a redirect to its CDN once access is granted; that
    redirect is the proof we need, so do not follow it (and never forward the token elsewhere)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def request(url: str, token: str | None = None, accept: str | None = None, method: str = "GET") -> tuple[int, dict, bytes]:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read() if method != "HEAD" else b""
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read() if exc.fp else b""


def fetch_blob(base: str, digest: str, token: str) -> tuple[int, bytes]:
    """GET a small blob; follow the registry's CDN redirect without our token."""
    code, headers, body = request(f"{base}/blobs/{digest}", token)
    if code in (301, 302, 303, 307, 308):
        location = headers.get("Location") or headers.get("location") or ""
        code, _, body = request(urllib.parse.urljoin(base, location))
    return code, body


def fail(msg: str) -> int:
    print(f"FAIL  {msg}")
    return 1


def failx(msg: str) -> tuple[int, None]:
    return fail(msg), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ref = ap.add_mutually_exclusive_group(required=True)
    ref.add_argument("--digest", help="sha256:<64 hex>, the digest you put in submission.json")
    ref.add_argument("--tag", help="resolve a tag to its digest first")
    ap.add_argument("--repository", default="solaimank05/agenthon-pluto-t4")
    ap.add_argument("--registry", default="ghcr.io")
    args = ap.parse_args()
    rc, _ = check(args.repository, args.registry, digest=args.digest, tag=args.tag)
    return rc


def check(repository: str, registry: str, digest: str | None = None, tag: str | None = None) -> tuple[int, str | None]:
    """Run every check; returns (exit code, the manifest digest when all checks pass)."""
    args = argparse.Namespace(repository=repository, registry=registry, digest=digest, tag=tag)
    if args.digest and not re.fullmatch(r"sha256:[0-9a-f]{64}", args.digest):
        return fail("digest must look like sha256:<64 lowercase hex>"), None
    base = f"https://{args.registry}/v2/{args.repository}"

    scope = urllib.parse.quote(f"repository:{args.repository}:pull")
    code, _, body = request(f"https://{args.registry}/token?scope={scope}&service={args.registry}")
    if code != 200:
        return failx(f"anonymous pull token refused (HTTP {code}). The package is private or does not exist: "
                    "GitHub -> Packages -> agenthon-pluto-t4 -> Package settings -> Change visibility -> Public.")
    token = json.loads(body)["token"]
    print("ok    anonymous pull token issued")

    ref_name = args.digest or args.tag
    code, headers, body = request(f"{base}/manifests/{ref_name}", token, ACCEPT)
    if code != 200:
        return failx(f"manifest {ref_name} not readable anonymously (HTTP {code}): {body[:200]!r}")
    digest = headers.get("Docker-Content-Digest") or headers.get("docker-content-digest") or args.digest
    print(f"ok    manifest readable anonymously: {digest}")
    manifest = json.loads(body)

    if manifest.get("mediaType") in INDEX_TYPES or "manifests" in manifest:
        amd64 = [m for m in manifest.get("manifests", [])
                 if (m.get("platform") or {}).get("os") == "linux" and (m.get("platform") or {}).get("architecture") == "amd64"]
        others = sorted({f"{(m.get('platform') or {}).get('os')}/{(m.get('platform') or {}).get('architecture')}"
                         for m in manifest.get("manifests", [])} - {"linux/amd64", "unknown/unknown"})
        if not amd64:
            return failx("the index has no linux/amd64 image: build with --platform linux/amd64")
        if others:
            print(f"WARN  the index also holds {others}; organizers advise a single-arch linux/amd64 image")
        code, _, body = request(f"{base}/manifests/{amd64[0]['digest']}", token, ACCEPT)
        if code != 200:
            return failx(f"linux/amd64 manifest not readable anonymously (HTTP {code})")
        manifest = json.loads(body)
        print("ok    linux/amd64 image found in the index")

    code, body = fetch_blob(base, manifest["config"]["digest"], token)
    if code != 200:
        return failx(f"image config not readable anonymously (HTTP {code})")
    config = json.loads(body)
    arch = f"{config.get('os')}/{config.get('architecture')}"
    if arch != "linux/amd64":
        return failx(f"image is {arch}, not linux/amd64")
    labels = (config.get("config") or {}).get("Labels") or {}
    if labels.get("qfbench2.interface_version") != "2.0":
        return failx(f'label qfbench2.interface_version="2.0" missing (labels: {labels})')
    volumes = (config.get("config") or {}).get("Volumes")
    if volumes:
        return failx(f"the image declares a Docker VOLUME {sorted(volumes)}: the Final cannot run it; "
                     "remove the VOLUME or use another base image")
    print(f"ok    linux/amd64, label qfbench2.interface_version=2.0, no VOLUME, "
          f"entrypoint {(config.get('config') or {}).get('Entrypoint')}")

    layers = manifest.get("layers", [])
    for layer in layers:
        code, _, _ = request(f"{base}/blobs/{layer['digest']}", token, method="HEAD")
        if code not in (200, 301, 302, 303, 307, 308):
            return failx(f"layer {layer['digest']} not readable anonymously (HTTP {code})")
    size_mb = sum(int(layer.get("size", 0)) for layer in layers) / 1e6
    print(f"ok    all {len(layers)} layers readable anonymously ({size_mb:.0f} MB compressed)")
    if args.tag:
        print(f"\ndigest for submission.json: {digest}")
    print("\nPASS  the image is anonymously pullable")
    return 0, digest


if __name__ == "__main__":
    sys.exit(main())
