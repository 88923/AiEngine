# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Manage AiMainServer users:  python -m AiMainServer.manage adduser <name>"""

from __future__ import annotations

import argparse
import getpass
import sys

from .config import load_config
from .users import add_user, load_users


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AiMainServer user management")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("adduser", help="create or replace a user")
    add.add_argument("username")
    add.add_argument("--password", help="password (omit to prompt)")
    sub.add_parser("listusers", help="list configured users")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.cmd == "adduser":
        password = args.password
        if not password:
            p1 = getpass.getpass("password for %s: " % args.username)
            p2 = getpass.getpass("repeat password: ")
            if p1 != p2:
                print("passwords do not match", file=sys.stderr)
                return 2
            password = p1
        try:
            add_user(cfg, args.username, password)
        except ValueError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        print("user %s saved" % args.username)
        return 0
    if args.cmd == "listusers":
        for name in sorted(load_users(cfg)):
            print(name)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
