"""Time first and second local Q6 decisions in fresh processes, without evicting OS caches."""

import json
import subprocess
import time

import context_trial as trial

from tinyseclm_core.parsing import parse_assessment


def main() -> None:
    """Use fixed synthetic single-turn examples, including prompt evaluation and output parsing."""
    examples = trial.challenge()
    runner = [trial.OUT / "qwen", trial.GGUF]
    timings = []
    for example in examples[:10]:
        request = json.dumps(trial.render(trial.PROMPT.render(example.messages))) + "\n"
        start = time.perf_counter()
        with subprocess.Popen(
            runner, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as p:
            assert p.stdin and p.stdout
            for repeat in range(2):
                if repeat:
                    start = time.perf_counter()
                p.stdin.write(request)
                p.stdin.flush()
                result = json.loads(p.stdout.readline())
                parse_assessment(result["raw"])
                timings.append(
                    dict(
                        id=example.example_id,
                        warm=repeat,
                        ms=1000 * (time.perf_counter() - start),
                        decode_ms=result["ms"],
                    )
                )
            p.stdin.close()
            if p.wait():
                raise RuntimeError("runner failed")
    path = trial.ROOT / "artifacts/joint-startup.json"
    path.write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
