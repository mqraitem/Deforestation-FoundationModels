"""Release held WSD branch jobs whose stable-phase snapshot exists (SGE only).

sweep/launch.py submits each branch job (--init_from <snapshot>) held until its
snapshot is written, so a branch starts as soon as the main run passes its decay start instead of
waiting for the whole main run. This script does the releasing: for each of the user's held jobs
whose arguments contain --init_from and whose snapshot file exists, it drops the job dependency
(-hold_jid, retargeted to a non-existent job id) and the user hold (qrls -h u).

Called automatically by a WSD main run right after it writes a snapshot (forestloss.checkpoint.release_branches,
with --snapshot <path>), and at the end of every launcher run. Safe to run by hand any time:
  python sweep/release_branches.py              # every ready branch
  python sweep/release_branches.py --dry_run
Self-contained (no repo imports) so the training job can call it cheaply.
"""
import argparse
import getpass
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

FINISHED_JOB_ID = "1"  # -hold_jid on a job that does not exist is satisfied immediately


def _run(command):
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def held_jobs():
    out = _run(["qstat", "-u", getpass.getuser(), "-s", "h", "-xml"])
    if out.returncode != 0:
        raise RuntimeError(f"qstat failed: {out.stderr.strip()}")
    return [job.findtext("JB_job_number") for job in ET.fromstring(out.stdout).iter("job_list")]


def job_details(job_id):
    """(cwd, args list, predecessor ids, name) of a queued job from `qstat -j`."""
    out = _run(["qstat", "-j", job_id])
    fields = {}
    for line in out.stdout.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    args = fields.get("job_args", "").split(",") if fields.get("job_args") else []
    preds = fields.get("jid_predecessor_list (req)", "")
    preds = [p for p in preds.replace(",", " ").split() if p != FINISHED_JOB_ID]
    return fields.get("cwd", ""), args, preds, fields.get("job_name", job_id)


def branch_snapshot(cwd, args):
    if "--init_from" not in args:
        return None
    i = args.index("--init_from")
    if i + 1 >= len(args):
        return None
    path = args[i + 1]
    return os.path.realpath(path if os.path.isabs(path) else os.path.join(cwd, path))


def release(job_id, preds, dry_run):
    if dry_run:
        return True
    ok = True
    if preds:
        ok &= _run(["qalter", "-hold_jid", FINISHED_JOB_ID, job_id]).returncode == 0
    result = _run(["qrls", "-h", "u", job_id])  # harmless if the job has no user hold
    ok &= result.returncode == 0 or "not" in (result.stdout + result.stderr).lower()
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", default=None, help="Only release branches starting from this snapshot.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if not shutil.which("qstat") or shutil.which("sbatch"):
        print("release_branches: SGE (qstat) only; nothing done.")
        return
    only = os.path.realpath(args.snapshot) if args.snapshot else None
    released = 0
    for job_id in held_jobs():
        cwd, job_args, preds, name = job_details(job_id)
        snapshot = branch_snapshot(cwd, job_args)
        if snapshot is None or (only and snapshot != only) or not os.path.exists(snapshot):
            continue
        ok = release(job_id, preds, args.dry_run)
        released += ok
        print(f"{'[dry-run] ' if args.dry_run else ''}{'released' if ok else 'FAILED to release'} "
              f"{job_id} {name} <- {os.path.relpath(snapshot, cwd or '.')}", flush=True)
    print(f"release_branches: {released} job(s) released.", flush=True)


if __name__ == "__main__":
    main()
