"""agentcheck CLI — probe local models for agent-readiness."""

import argparse
import json
import sys

from . import __version__
from . import report
from .checks import CHECKS, CheckResult, run_check
from .diagnose import NOT_READY, FIXES, VERDICT_LABEL, diagnose
from .runtimes import OLLAMA_DEFAULT, detect, list_models, model_meta


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentcheck",
        description="Test whether your local LLMs can actually drive agents: "
        "tool calling, streaming, schema compliance, multi-turn tool use.",
    )
    p.add_argument("models", nargs="*", help="models to check (default: every installed model)")
    p.add_argument("--endpoint", default=OLLAMA_DEFAULT,
                   help="runtime base URL — Ollama or any OpenAI-compatible server (default: %(default)s)")
    p.add_argument("--quick", action="store_true",
                   help="run only the six core checks (faster; skips many-tools, chaining, "
                        "parallel, fidelity, and long-context)")
    p.add_argument("--trials", type=int, default=2,
                   help="trials per check; tool calling is stochastic (default: %(default)s)")
    p.add_argument("--temperature", type=float, default=0.1,
                   help="sampling temperature used for checks (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=120.0,
                   help="per-request timeout in seconds (default: %(default)s)")
    p.add_argument("--json", action="store_true", dest="as_json",
                   help="emit machine-readable JSON instead of the report")
    p.add_argument("--version", action="version", version=f"agentcheck {__version__}")
    return p


def _check_model(rt, name, args, quiet: bool) -> dict:
    meta = model_meta(rt, name)
    if not quiet:
        report.model_header(meta)

    checks = [(i, l, f) for i, l, f, in_quick in CHECKS if in_quick or not args.quick]
    results: list[CheckResult] = []
    skip_rest = False
    for check_id, label, fn in checks:
        if skip_rest:
            results.append(CheckResult(check_id, label, []))
            if not quiet:
                report.check_line(results[-1])
            continue
        trials = run_check(fn, rt, name, args.temperature, args.timeout, args.trials)
        result = CheckResult(check_id, label, trials)
        results.append(result)
        if not quiet:
            report.check_line(result)
        # if the model can't make a single basic tool call, the rest is noise
        if check_id == "tools_api" and result.status == "fail":
            skip_rest = True

    verdict, score, profile, fixes, notes = diagnose(results, meta, rt)
    if not quiet:
        report.verdict_block(verdict, score, profile, fixes, notes)

    return {
        "model": name,
        "parameter_size": meta.parameter_size,
        "quantization": meta.quantization,
        "context_length": meta.context_length,
        "verdict": verdict,
        "verdict_label": VERDICT_LABEL[verdict],
        "score": score,
        "profile": profile,
        "fixes": fixes,
        "notes": notes,
        "checks": [
            {
                "id": r.id,
                "label": r.label,
                "status": r.status,
                "passes": r.passes,
                "trials": r.total,
                "failure_mode": r.failure_mode,
                "failure_note": r.failure_note,
            }
            for r in results
        ],
    }


def main(argv=None) -> None:
    args = _parser().parse_args(argv)

    try:
        rt = detect(args.endpoint)
    except Exception:
        sys.exit(
            f"No runtime found at {args.endpoint}.\n"
            "Is Ollama running? Start it with: ollama serve\n"
            "Or point at any OpenAI-compatible server: agentcheck --endpoint http://localhost:1234"
        )

    models = args.models or list_models(rt)
    if not models:
        sys.exit(f"No models installed at {args.endpoint}. Pull one first, e.g.: ollama pull qwen3")

    quiet = args.as_json
    if not quiet:
        report.header(rt, len(models), __version__)

    outputs = []
    try:
        for name in models:
            outputs.append(_check_model(rt, name, args, quiet))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)

    if args.as_json:
        print(json.dumps({
            "agentcheck": __version__,
            "endpoint": rt.endpoint,
            "runtime": rt.label,
            "models": outputs,
        }, indent=2))
    else:
        report.summary([(o["model"], o["verdict"], o["score"]) for o in outputs])

    verdicts = {o["verdict"] for o in outputs}
    if NOT_READY in verdicts:
        sys.exit(2)
    if FIXES in verdicts:
        sys.exit(1)


if __name__ == "__main__":
    main()
