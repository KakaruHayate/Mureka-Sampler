#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Fail if a commit is attributed to an identity this repository does not own.

Why this exists: 25 commits were once pushed using a *different* GitHub account's
noreply address (kakaru@users.noreply.github.com). GitHub attributes by email, so they
showed up as a second contributor, and fixing that required rewriting history. A single
wrong `user.email` on one machine is enough to reintroduce it silently, so it is checked
in CI instead of relying on people noticing.

Allowlist, and why each entry is legitimate:

  kakaru.hk@hotmail.com
      The canonical identity (git CLI on the maintainer's machine).

  97896816+KakaruHayate@users.noreply.github.com
      GitHub's web editor. The numeric prefix is the account id, which is what makes
      GitHub able to link it to the owner. A hand-written
      "kakaru@users.noreply.github.com" has no prefix, resolves to whichever account
      owns that name, and is exactly the mistake this script catches.

  noreply@github.com
      Committer of web-editor commits; not an author identity.

Usage:
  python tools/check_identity.py                # scan the current branch
  python tools/check_identity.py --rev <range>  # scan a specific range
"""
import argparse
import re
import subprocess
import sys

CANONICAL = "kakaru.hk@hotmail.com"
WEB_NOREPLY = "97896816+KakaruHayate@users.noreply.github.com"
PROCESS_NOREPLY = "noreply@github.com"

ALLOWED_AUTHORS = {CANONICAL, WEB_NOREPLY}
ALLOWED_COMMITTERS = {CANONICAL, WEB_NOREPLY, PROCESS_NOREPLY}

# Any *@users.noreply.github.com must carry the account id, or it will be attributed to
# a different account than the one that owns this repository.
NOREPLY = re.compile(r"^(?P<id>\d+)?\+?(?P<user>[^@]+)@users\.noreply\.github\.com$")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("git %s failed: %s" % (" ".join(args), r.stderr.strip()))
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="HEAD", help="revision or range to scan")
    a = ap.parse_args()

    out = git("log", a.rev, "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce")
    problems = []
    seen = 0
    for line in out.splitlines():
        if not line.strip():
            continue
        seen += 1
        sha, aname, amail, cname, cmail = line.split("\x1f")
        short = sha[:8]

        if amail not in ALLOWED_AUTHORS:
            problems.append("%s  author %s <%s> not allowed" % (short, aname, amail))
        if cmail not in ALLOWED_COMMITTERS:
            problems.append("%s  committer %s <%s> not allowed" % (short, cname, cmail))

        for role, mail in (("author", amail), ("committer", cmail)):
            m = NOREPLY.match(mail)
            if m and not m.group("id"):
                problems.append(
                    "%s  %s <%s> is a noreply address without an account id, so GitHub "
                    "attributes it to whichever account owns the name" % (short, role, mail))

    if problems:
        print("commit identity problems in %s:" % a.rev)
        for p in problems:
            print("  " + p)
        print("\nFix the git identity (see .mailmap and docs/NOTES.md), then rewrite if "
              "the commits are already pushed.")
        return 1

    print("commit identities ok: %d commit(s) scanned, all attributed to this repository"
          % seen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
