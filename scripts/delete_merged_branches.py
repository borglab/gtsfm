#!/usr/bin/env python3
"""Delete branches fully merged into a fetched base; dry-run unless --apply is given.

Examples:
    python scripts/delete_merged_branches.py --write-list /tmp/branches.txt
    # Review the file; remove or comment out entries you want to keep.
    python scripts/delete_merged_branches.py --branches-file /tmp/branches.txt
    python scripts/delete_merged_branches.py --branches-file /tmp/branches.txt --apply

By default, inspect every configured remote. Protect master/main, remote default
branches, checked-out local branches, and their upstream branches. Only ancestry
merges count; squash/cherry-pick equivalence is deliberately not inferred.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def git(*args: str) -> str:
    """Run Git, raising on failure and preserving diagnostic output."""
    return subprocess.check_output(["git", *args], text=True).strip()


def occupied_branches() -> set[str]:
    """Return full refs checked out in any registered worktree."""
    return {
        line[len("branch ") :]
        for line in git("worktree", "list", "--porcelain").splitlines()
        if line.startswith("branch ")
    }


def upstreams(refs: set[str]) -> set[str]:
    """Return upstream refs of the specified local branches."""
    result = set()
    for line in git("for-each-ref", "--format=%(refname) %(upstream)", "refs/heads").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in refs:
            result.add(fields[1])
    return result


def main() -> int:
    """Refresh refs, report candidates, and optionally delete guarded branch tips."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Actually delete branches (default: dry run).")
    parser.add_argument("--base", default="origin/master", help="Merge target (default: origin/master).")
    parser.add_argument("--remote", action="append", help="Remote to inspect; repeatable (default: all).")
    parser.add_argument("--protect", action="append", default=[], help="Additional branch name to protect; repeatable.")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--write-list", type=Path, help="Write candidates as full-ref/commit pairs for review.")
    files.add_argument("--branches-file", type=Path, help="Select only reviewed full-ref/commit pairs from this file.")
    args = parser.parse_args()
    if args.apply and args.branches_file is None:
        parser.error("--apply requires --branches-file containing your reviewed branches.")
    reviewed = {}
    if args.branches_file is not None:
        try:
            for number, line in enumerate(args.branches_file.read_text().splitlines(), 1):
                fields = line.split("#", 1)[0].split()
                if not fields:
                    continue
                if len(fields) != 2 or fields[0] in reviewed:
                    parser.error(f"Invalid or duplicate entry on line {number}; expected: full-ref commit-id")
                reviewed[fields[0]] = fields[1]
        except OSError as error:
            parser.error(str(error))
    configured = git("remote").splitlines()
    remotes = list(dict.fromkeys(args.remote if args.remote is not None else configured))
    if any(remote not in configured for remote in remotes):
        parser.error("Every --remote must name a configured Git remote.")

    # Complete every fetch before any deletion. A failed fetch aborts the run.
    for remote in remotes:
        git("fetch", "--prune", "--", remote)
    base_oid = git("rev-parse", "--verify", f"{args.base}^{{commit}}")
    base_ref = git("rev-parse", "--symbolic-full-name", args.base)
    protected_names = {"master", "main", *args.protect}
    for remote in remotes:
        # Query the server, rather than relying on a potentially stale remote/HEAD.
        for line in git("ls-remote", "--symref", "--", remote, "HEAD").splitlines():
            if line.startswith("ref: refs/heads/"):
                protected_names.add(line.split()[1][len("refs/heads/") :])

    rows = git("for-each-ref", f"--merged={base_oid}", "--format=%(refname) %(objectname) %(symref)",
               "refs/heads", "refs/remotes").splitlines()
    candidates = []
    occupied = occupied_branches()
    protected_upstreams = upstreams(occupied)
    for row in rows:
        fields = row.split()
        if len(fields) != 2:  # Ignore symbolic refs such as origin/HEAD.
            continue
        ref, oid = fields
        remote = None
        if ref.startswith("refs/heads/"):
            name = ref[len("refs/heads/") :]
        else:
            matches = [r for r in remotes if ref.startswith(f"refs/remotes/{r}/")]
            if not matches:
                continue
            remote = max(matches, key=len)
            name = ref[len(f"refs/remotes/{remote}/") :]
        if (
            name in protected_names
            or ref == base_ref
            or f"refs/heads/{name}" in occupied
            or ref in protected_upstreams
        ):
            continue
        candidates.append((ref, oid, remote, name))

    if args.branches_file is not None:
        eligible = {ref: oid for ref, oid, _, _ in candidates}
        invalid = [ref for ref, oid in reviewed.items() if eligible.get(ref) != oid]
        if invalid:
            parser.error(
                "No branches deleted. Entries changed, missing, protected, or no longer merged: "
                + ", ".join(invalid)
            )
        candidates = [entry for entry in candidates if entry[0] in reviewed]
    if args.write_list is not None:
        # Exclusive creation prevents accidentally overwriting a previously reviewed list.
        try:
            with args.write_list.open("x") as output:
                output.write(
                    f"# Candidates merged into {args.base} ({base_oid})\n"
                    "# Keep only branches to delete. Remove lines or prefix them with # to keep branches.\n"
                    "# Each entry pins a full Git ref and its reviewed commit ID.\n"
                )
                for ref, oid, _, _ in candidates:
                    output.write(f"{ref} {oid}\n")
        except OSError as error:
            parser.error(str(error))
        print(f"Review list written to {args.write_list}", flush=True)

    print(f"Base: {args.base} ({base_oid[:12]}); mode: {'APPLY' if args.apply else 'DRY RUN'}", flush=True)
    failures = 0
    for ref, oid, remote, name in candidates:
        print(f"{'Delete' if args.apply else 'Would delete'} {ref} ({oid[:12]})", flush=True)
        if not args.apply:
            continue
        try:
            # Recheck worktrees before each mutation, including remote upstreams.
            occupied = occupied_branches()
            if f"refs/heads/{name}" in occupied or ref in upstreams(occupied):
                print(f"  Skipped: now used by a worktree: {ref}", flush=True)
                continue
            if git("rev-parse", "--verify", f"{args.base}^{{commit}}") != base_oid:
                raise RuntimeError("Base changed during cleanup; rerun to recompute candidates.")
            if remote is None:
                # Expected-old-value makes deletion fail if the local branch moved.
                git("update-ref", "-d", ref, oid)
            else:
                # The lease rejects deletion if the server branch moved since fetch.
                server_ref = f"refs/heads/{name}"
                git("push", f"--force-with-lease={server_ref}:{oid}", "--", remote, f":{server_ref}")
        except (subprocess.CalledProcessError, RuntimeError) as error:
            print(f"  Failed: {error}", file=sys.stderr)
            failures += 1
    print(f"Identified {len(candidates)} candidates; {failures} failures.", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
