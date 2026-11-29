"""Bounded real-GPU resume verification, using development images only."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import experiment_lock, read_completed
from vggt_budget.planning import make_plan, read_json, write_json


def main():
    output = ROOT/"outputs/resume_check_v2"
    if (output/"results.jsonl").exists():
        raise FileExistsError("Resume check already exists; keep prior evidence")
    config = read_json(ROOT/"configs/development_v2.json")
    config.update(name="resume-verification-development-only", long_edges=[224], view_counts=[4], execution_order_seed=None)
    config.pop("detail_controls")
    plan = make_plan(read_json(ROOT/"data/manifests/pipes.json"), config)
    path = ROOT/"outputs/resume_check_plan.json"
    write_json(path, plan)
    command = [sys.executable, "-u", "-m", "vggt_budget", "run", "--plan", str(path), "--output", str(output)]
    subprocess.run(command+["--limit", "1"], check=True)
    assert len(read_completed(output/"results.jsonl")) == 1
    first = (output/"results.jsonl").read_bytes()
    assert read_json(output/"metadata.json")["status"] == "partial"
    subprocess.run(command+["--resume"], check=True)
    assert (output/"results.jsonl").read_bytes().startswith(first)
    rows = read_completed(output/"results.jsonl")
    assert len(rows) == 3 and all(r["status"] == "ok" for r in rows)
    metadata = read_json(output/"metadata.json")
    assert metadata["status"] == "completed" and len(metadata["sessions"]) == 2
    repeat = subprocess.run(command+["--resume"], capture_output=True, text=True, check=True)
    assert "Already complete" in repeat.stdout
    assert read_json(output/"metadata.json") == metadata
    with experiment_lock(output):
        try:
            with experiment_lock(output):
                raise AssertionError("Duplicate process lock acquired")
        except RuntimeError:
            pass
    changed = make_plan(plan["manifest"], {**config, "name": "changed-plan-test"})
    tampered = ROOT/"outputs/resume_changed_plan.json"
    write_json(tampered, changed)
    rejected = subprocess.run([sys.executable, "-m", "vggt_budget", "run", "--plan", str(tampered),
                               "--output", str(output), "--resume"], capture_output=True, text=True)
    assert rejected.returncode != 0 and "Cannot resume a run with changed" in rejected.stderr
    write_json(ROOT/"results/preflight_20261129/resume_verification.json", {
        "scene": "pipes", "settings": 3, "first_session_settings": 1, "second_session_settings": 2,
        "completed_rows_preserved": True, "already_complete_does_not_reload": True,
        "duplicate_process_rejected": True, "changed_plan_rejected": True})
    print("Resume, completed-run skip, process lock and changed-plan rejection verified")


if __name__ == "__main__":
    main()
