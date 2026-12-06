"""Job submission: SGE (qsub, e.g. BU SCC) or Slurm (sbatch), picked automatically.

sbatch if it is on PATH, else qsub; force one with JOB_SCHEDULER=slurm|sge. Every job runs
sweep/job.sh <python args>. `hold` makes a job wait for another job (WSD branches wait for their main run).
Jobs get 1 GPU unless gpu=False. Any script can be submitted from the command line, logs in artifacts/logs/:
  python -m sweep.cluster --time 4:00:00 evaluate.py
  python -m sweep.cluster --cpu --time 4:00:00 spectral_baseline.py

SGE settings (environment overrides):
  SGE_PROJECT      (default ivc-ml)    qsub -P
  SGE_GPU_C        (default 7.0)       -l gpu_c, minimum GPU compute capability (submit() may raise it per job)
  SGE_GPU_EXCLUDE  (default RTXP6000)  GPU types to avoid, comma-separated. torch 2.5.1+cu124 has kernels up to
                   sm_90 only; RTX PRO 6000 (Blackwell, cc 12.0) fails with "no kernel image is available".
Slurm settings: SLURM_PARTITION, SLURM_ACCOUNT, SLURM_QOS.
"""
import argparse
import getpass
import os
import re
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET

from forestloss.paths import ARTIFACTS_DIR, REPO_ROOT

JOB_SCRIPT = os.path.join(REPO_ROOT, "sweep", "job.sh")
SGE_PROJECT = os.environ.get("SGE_PROJECT", "ivc-ml")
SGE_GPU_C = os.environ.get("SGE_GPU_C", "7.0")
SGE_GPU_EXCLUDE = [t.strip() for t in os.environ.get("SGE_GPU_EXCLUDE", "RTXP6000").split(",") if t.strip()]


def scheduler():
    forced = os.environ.get("JOB_SCHEDULER")
    if forced:
        if forced not in ("slurm", "sge"):
            raise ValueError(f"JOB_SCHEDULER must be slurm or sge, got {forced}")
        return forced
    if shutil.which("sbatch"):
        return "slurm"
    if shutil.which("qsub"):
        return "sge"
    raise RuntimeError("Neither sbatch nor qsub found on PATH")


def job_name(name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:128] or "forestloss"
    return "j" + name if name[0].isdigit() else name  # SGE job names must not start with a digit


def sge_command(python_args, log, name, *, time, gpu=True, gpu_mem=None, gpu_c=None, hold=None, cpus=8):
    cmd = ["qsub", "-terse", "-P", SGE_PROJECT, "-N", job_name(name), "-wd", REPO_ROOT, "-o", os.path.abspath(log),
           "-j", "y", "-V", "-S", "/bin/bash", "-l", f"h_rt={time}", "-pe", "omp", str(cpus)]
    if gpu:
        cmd += ["-l", "gpus=1", "-l", f"gpu_c={gpu_c or SGE_GPU_C}"]
    if gpu and gpu_mem:
        cmd += ["-l", f"gpu_memory={gpu_mem}"]
    if gpu and SGE_GPU_EXCLUDE:
        cmd += ["-l", "gpu_type=" + "&".join(f"!{t}" for t in SGE_GPU_EXCLUDE)]
    if hold:
        cmd += ["-hold_jid", str(hold)]
    return cmd + [JOB_SCRIPT, *python_args]


def slurm_command(python_args, log, name, *, time, gpu=True, hold=None, cpus=8, mem="64G"):
    cmd = ["sbatch", "--parsable", "--partition", os.environ.get("SLURM_PARTITION", "rtx-batch,b200-batch"),
           "--job-name", job_name(name), "--chdir", REPO_ROOT, "--cpus-per-task", str(cpus), "--mem", mem, "--time", time,
           "--output", log, "--open-mode", "append"]  # a requeued job appends to its log
    if gpu:
        cmd += ["--gpus", "1"]
    for flag, var in (("--account", "SLURM_ACCOUNT"), ("--qos", "SLURM_QOS")):
        if os.environ.get(var):
            cmd += [flag, os.environ[var]]
    if hold:
        cmd += ["--dependency", f"afterok:{hold}"]
    return cmd + [JOB_SCRIPT, *python_args]


def submit(python_args, log, name, *, time, gpu=True, gpu_mem=None, gpu_c=None, hold=None, cpus=8):
    """Submit `python <python_args>` as a job (1 GPU unless gpu=False); returns the job id."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    if scheduler() == "sge":
        cmd = sge_command(python_args, log, name, time=time, gpu=gpu, gpu_mem=gpu_mem, gpu_c=gpu_c, hold=hold, cpus=cpus)
    else:
        cmd = slurm_command(python_args, log, name, time=time, gpu=gpu, hold=hold, cpus=cpus)
    print(shlex.join(cmd))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
    job_id = out.split(";")[0] if scheduler() == "slurm" else out.split(".")[0]
    print(f"  -> job {job_id}")
    return job_id


def active_jobs():
    """{job name: job id} of this user's queued or running jobs."""
    user = getpass.getuser()
    if scheduler() == "slurm":
        out = subprocess.run(["squeue", "-h", "-u", user, "-o", "%j %i"], check=True, capture_output=True, text=True)
        return dict(line.split() for line in out.stdout.splitlines() if line.strip())
    out = subprocess.run(["qstat", "-u", user, "-xml"], check=True, capture_output=True, text=True)
    return {j.findtext("JB_name"): j.findtext("JB_job_number") for j in ET.fromstring(out.stdout).iter("job_list")
            if j.findtext("JB_name") and j.findtext("JB_job_number")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Submit one script as a cluster job (runs `python <script> <args>`).")
    p.add_argument("--cpu", action="store_true", help="No GPU.")
    p.add_argument("--time", default="4:00:00")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--gpu_mem", default=None)
    p.add_argument("--name", default=None, help="Job and log name (default: the script name).")
    p.add_argument("script", nargs=argparse.REMAINDER, help="script.py [its arguments]")
    a = p.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.script[0]))[0]
    submit(a.script, os.path.join(ARTIFACTS_DIR, "logs", f"{name}.log"), name, time=a.time, gpu=not a.cpu,
           gpu_mem=a.gpu_mem, cpus=a.cpus)
