"""CLI entry points that register this task before delegating to mjlab.

mjlab's ``train`` / ``play`` entry points only import the built-in task package, so a
task registered by an external package has to be imported first. These wrappers do that
and then hand over ``sys.argv`` unchanged:

    k1-train Mjlab-Goalkeeper-Save-K1 --env.scene.num-envs 4096
    k1-play  Mjlab-Goalkeeper-SaveDR-K1 --checkpoint-file <model.pt>
    python -m k1_goalkeeper_mjlab.cli list-envs
"""

from __future__ import annotations

import sys


def train() -> None:
  import k1_goalkeeper_mjlab  # noqa: F401  (registers the task)

  from mjlab.scripts.train import main

  main()


def play() -> None:
  import k1_goalkeeper_mjlab  # noqa: F401  (registers the task)

  from mjlab.scripts.play import main

  main()


def list_envs() -> None:
  import k1_goalkeeper_mjlab  # noqa: F401  (registers the task)

  from mjlab.tasks.registry import list_tasks

  for task in list_tasks():
    print(task)


def main() -> None:
  if len(sys.argv) < 2 or sys.argv[1] not in {"train", "play", "list-envs"}:
    print(__doc__)
    raise SystemExit(2)
  command = sys.argv.pop(1)
  {"train": train, "play": play, "list-envs": list_envs}[command]()


if __name__ == "__main__":
  main()
