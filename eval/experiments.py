import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from src.app import load_documents
from src.chains import make_chains, make_router
from src.graph import build_agent, context
from src.tools import citation_errors


ROOT = Path(__file__).resolve().parents[1]


class CountCalls(BaseCallbackHandler):
    count = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.count += len(messages)


def documents_for(case: dict, draft: str, prior: str | None = None):
    demo = ROOT / "data" / "demo"
    paths = {"guion": demo / draft, "informe": demo / "informe.txt",
             "rubrica": demo / "rubrica.txt"}
    if prior:
        paths["guion_anterior"] = demo / prior
    if case["id"] == "SIM04":
        paths["diapositivas"] = demo / "diapositivas.txt"
    return load_documents(paths)


def case_turns(case):
    if "prior" in case:
        yield "Revisa el guion inicial y detecta sus debilidades.", documents_for(case, case["prior"])
    if "setup" in case:
        yield case["setup"], documents_for(case, case["draft"])
    yield case["request"], documents_for(case, case["draft"], case.get("prior"))


def run_router(cases, model, experiment):
    variants = ["precisa", "variada", "creativa"] if experiment == "e1" else [
        "zero-shot", "few-shot", "cot"
    ]
    for variant in variants:
        router = (make_router(model, config=variant) if experiment == "e1"
                  else make_router(model, strategy=variant))
        for repetition in range(1, 4 if experiment == "e1" else 2):
            for case in cases:
                started = perf_counter()
                prediction = error = ""
                try:
                    prediction = router.invoke({"request": case["request"]}).route
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                yield {"case_id": case["id"], "variant": variant, "run": repetition,
                       "expected": case["route"], "predicted": prediction,
                       "correct": int(prediction == case["route"]),
                       "latency_s": round(perf_counter() - started, 3), "error": error}


def run_designs(cases, model):
    graph = build_agent(model)
    baseline = make_chains(model)["baseline"]
    for variant in ("cadena_simple", "grafo"):
        for case in cases:
            counter = CountCalls()
            config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [counter]}
            history = []
            route = error = ""
            items = passages = trace = []
            started = perf_counter()
            try:
                for request, documents in case_turns(case):
                    if variant == "grafo":
                        result = graph.invoke({"request": request, "documents": documents}, config)
                        items, passages, route, trace = (
                            result["items"], result["passages"], result["route"], result["trace"]
                        )
                    else:
                        result = baseline.invoke(context({"request": request, "history": history},
                                                         documents), config)
                        items = [finding.model_dump() for finding in result.hallazgos]
                        passages, route = documents, result.route
                        history.append({"solicitud": request, "ruta": route, "hallazgos": items})
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            latency = round(perf_counter() - started, 3)
            expected = set(case["types"])
            detected = {item["tipo"] for item in items}
            type_match = expected.issubset(detected) if expected else not detected
            invalid = len(citation_errors(items, passages, route))
            yield {
                "case_id": case["id"], "variant": variant, "expected_route": case["route"],
                "predicted_route": route, "expected_types": sorted(expected),
                "criterion": case["criterion"], "types_match": int(type_match),
                "invalid_citations_findings": invalid, "llm_calls": counter.count,
                "latency_s": latency, "items": items, "passages": passages,
                "trace": trace, "error": error, "manual_success": "", "manual_notes": "",
            }


def write_results(output: Path, name: str, rows: list[dict]):
    (output / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    for variant, group in groups.items():
        latency = mean(row["latency_s"] for row in group)
        if name == "e3":
            calls = mean(row["llm_calls"] for row in group)
            print(f"{variant}: {latency:.2f} s promedio, {calls:.2f} llamadas promedio; "
                  "califica manual_success según el criterio y las citas.")
        else:
            accuracy = mean(row["correct"] for row in group)
            print(f"{variant}: exactitud {accuracy:.1%}, latencia media {latency:.2f} s")
            if name == "e1":
                predictions = defaultdict(list)
                for row in group:
                    predictions[row["case_id"]].append(row["predicted"])
                consistent = sum(
                    len(set(labels)) == 1 and all(labels) for labels in predictions.values()
                )
                print(f"  Consistencia: {consistent}/{len(predictions)} casos")


def main():
    parser = argparse.ArgumentParser(description="Ejecuta experimentos con Ollama y guarda resultados.")
    parser.add_argument("experiment", choices=["e1", "e2", "e3"])
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--case", help="Ejecuta solo este ID para una prueba rápida.")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    args = parser.parse_args()
    cases = json.loads((ROOT / "eval" / "test_cases.json").read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error("ID desconocido")
    if args.experiment == "e3":
        rows = list(run_designs(cases, args.model))
    else:
        rows = list(run_router(cases, args.model, args.experiment))
    args.out.mkdir(parents=True, exist_ok=True)
    write_results(args.out, args.experiment, rows)


if __name__ == "__main__":
    main()
