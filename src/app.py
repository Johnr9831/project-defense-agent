import argparse
from pathlib import Path
from uuid import uuid4

from .graph import build_agent
from .tools import load_passages


def load_documents(manifest: dict[str, Path]):
    return [passage for role, path in manifest.items() for passage in load_passages(path, role)]


def show_result(result: dict):
    print(f"\nRuta: {result['route']}")
    by_id = {passage["id"]: passage for passage in result["passages"]}
    for item in result["items"]:
        print(f"\n[{item['tipo']}] {item['observacion']}")
        print(f"  Sugerencia: {item['sugerencia']}")
        for cite in item["citas"]:
            passage = by_id[cite["chunk_id"]]
            print(f"  {passage['source']}, {passage['location']}: «{cite['texto']}»")
    if not result["items"]:
        print("No se encontraron hallazgos verificables con los pasajes recuperados.")
    if result["pending_count"]:
        print(f"\nHallazgos omitidos tras verificar: {result['pending_count']}")
        for problem in result["verification_errors"]:
            print(f"  {problem}")
    print("Traza:", " → ".join(result["trace"]))


def main():
    parser = argparse.ArgumentParser(description="Asistente local para defensas de proyectos")
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--informe", type=Path)
    parser.add_argument("--guion", type=Path)
    parser.add_argument("--rubrica", type=Path)
    parser.add_argument("--diapositivas", type=Path)
    args = parser.parse_args()

    manifest = {key: value for key, value in vars(args).items()
                if key in {"informe", "guion", "rubrica", "diapositivas"} and value is not None}
    demo = Path(__file__).resolve().parents[1] / "data" / "demo"
    if args.demo:
        manifest = {"informe": demo / "informe.txt", "guion": demo / "guion_v1.txt",
                    "rubrica": demo / "rubrica.txt", "diapositivas": demo / "diapositivas.txt"}
    if {"informe", "guion"} - manifest.keys():
        parser.error("usa --demo o indica --informe y --guion.")
    try:
        documents = load_documents(manifest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    graph = build_agent(args.model)
    config = {"configurable": {"thread_id": str(uuid4())}}
    print("Escribe una solicitud de revisión, comparación o práctica.")
    if args.demo:
        print("Para cargar el segundo guion de ejemplo escribe /demo-v2.")
    print('Para cambiar el guion escribe /version "ruta al archivo". Para cerrar, /salir.')
    while True:
        try:
            request = input("\nDefensa> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not request:
            continue
        if request == "/salir":
            return
        if (request == "/demo-v2" and args.demo) or request.startswith("/version "):
            path = demo / "guion_v2.txt" if request == "/demo-v2" else Path(request[9:].strip(' "\''))
            updated = {**manifest, "guion_anterior": manifest["guion"], "guion": path}
            if path == manifest["guion"]:
                print("Ese guion ya está cargado.")
                continue
            try:
                documents = load_documents(updated)
            except (OSError, ValueError) as exc:
                print(f"No se pudo cargar el guion: {exc}")
                continue
            manifest = updated
            print(f"Guion cargado: {path.name}. Ahora puedes pedir una comparación.")
            continue
        try:
            result = graph.invoke({"request": request, "documents": documents}, config)
            show_result(result)
        except Exception as exc:
            print(f"No se pudo completar el turno ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    main()
