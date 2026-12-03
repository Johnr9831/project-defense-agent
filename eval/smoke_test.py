"""Exercise the real chains and graph with scripted model responses."""
import json
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.graph import build_agent, pending_focus

from .experiments import documents_for


def finding(kind, observation, *citations):
    return {
        "tipo": kind,
        "observacion": observation,
        "sugerencia": "Prepara una explicación basada en el informe.",
        "citas": [{"chunk_id": key, "texto": quote} for key, quote in citations],
    }


def scripted_reply(prompt, format):
    assert format["type"] == "object"
    messages = prompt.to_messages()
    system, human = messages[0].content, messages[-1].content
    if system.startswith("Clasifica"):
        route = "mock_defense" if "Practica" in human else "compare" if "Compara" in human else "review"
        payload = {"route": route}
    elif "Corrige solamente" in system:
        if "Ruta: compare" in human:
            assert "Cita inválida: informe-3." in human
            choices = format["$defs"]["ComparisonChoice"]["properties"]
            assert "guion_anterior-3" in choices["anterior"]["enum"]
            assert "guion-3" in choices["actual"]["enum"]
            assert "informe-3" not in choices["anterior"]["enum"]
            payload = {"hallazgos": [{
                "tipo": "pendiente", "observacion": "Sigue la afirmación de cien usuarios.",
                "sugerencia": "Presenta una prueba de carga.",
                "anterior": "guion_anterior-3", "actual": "guion-3",
            }]}
        elif "Ruta: mock_defense" in human:
            assert "Sigue la afirmación de cien usuarios." in human
            assert "no corresponde a la ruta mock_defense" in human
            assert format["$defs"]["MockFinding"]["properties"]["tipo"]["const"] == "pregunta"
            payload = {"hallazgos": [finding("pregunta", "¿Cómo comprobarías la capacidad de cien usuarios?",
                                           ("guion-3", "La aplicación puede atender a cien usuarios simultáneos."))]}
        elif "Fallo persistente" in human:
            payload = {"hallazgos": [finding("contradiccion", "Resultado incorrecto",
                                           ("informe-99", "Pruebas exitosas"))]}
        else:
            payload = {"hallazgos": [finding("contradiccion", "Pasaron cuatro pruebas.",
                                           ("informe-1", "Cuatro fueron exitosas."))]}
    elif "Identifica contradicciones" in system:
        payload = {"hallazgos": [finding("contradiccion", "Resultado incorrecto",
                                       ("informe-99", "Pruebas exitosas"))]}
    elif "Detecta repeticiones" in system:
        payload = {"hallazgos": [finding("omision", "Falta una limitación.",
                                       ("rubrica-1", "mencionar al menos una limitación"))]}
    elif "Contrasta el guion" in system:
        assert "Pasaron cuatro pruebas." in human
        payload = {"hallazgos": [
            {"tipo": "corregido", "observacion": "El conteo se corrigió.",
             "sugerencia": "Menciona las cuatro pruebas.", "anterior": "guion_anterior-1", "actual": "guion-1"},
            {"tipo": "pendiente", "observacion": "Menciona cien usuarios.",
             "sugerencia": "Presenta una prueba de carga.", "anterior": "informe-3", "actual": "guion-3"},
        ]}
    elif "Genera una pregunta" in system:
        assert "El conteo se corrigió." in human
        assert "Asunto previo al que puede referirse la solicitud: Sigue pendiente" in human
        payload = {"hallazgos": [finding("contradiccion", "La cita existe, pero este tipo es incorrecto.",
                                       ("informe-1", "Cuatro fueron exitosas."))]}
    else:
        raise AssertionError(system)
    return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def main():
    with patch("src.chains.model_for", return_value=RunnableLambda(scripted_reply)):
        graph = build_agent()
    case = {"id": "SMOKE"}
    config = {"configurable": {"thread_id": "smoke"}}
    v1 = documents_for(case, "guion_v1.txt")
    v2 = documents_for(case, "guion_v2.txt", "guion_v1.txt")
    review = graph.invoke({"request": "Revisa el guion.", "documents": v1}, config)
    assert review["trace"] == ["enrutar", "recuperar", "review", "verificar", "reparar",
                               "verificar", "responder"]
    assert review["pending_count"] == 0
    assert {item["tipo"] for item in review["items"]} == {"omision", "contradiccion"}
    assert any(p["id"] == "informe-1" for p in review["passages"])
    compare_request = (
        "Compara los guiones. ¿Se corrigió el conteo? "
        "¿Sigue pendiente la afirmación sobre los cien usuarios simultáneos?"
    )
    compare = graph.invoke({"request": compare_request, "documents": v2}, config)
    assert "cien usuarios simultáneos" in pending_focus({
        "request": "Hazme una pregunta sobre esa afirmación pendiente.",
        "history": [{"ruta": "compare", "solicitud": compare_request, "hallazgos": []}],
    })
    assert "Cuatro de cinco pruebas fueron exitosas." in compare["items"][0]["citas"][1]["texto"]
    assert [item["tipo"] for item in compare["items"]] == ["corregido", "pendiente"]
    assert compare["retries"] == 1
    practice = graph.invoke({"request": "Practica con otra pregunta.", "documents": v2}, config)
    assert practice["items"][0]["tipo"] == "pregunta"
    assert "cien usuarios" in practice["items"][0]["observacion"]
    assert practice["retries"] == 1
    failure = graph.invoke(
        {"request": "Fallo persistente. Revisa el guion.", "documents": v1},
        {"configurable": {"thread_id": "smoke-failure"}},
    )
    assert failure["trace"].count("reparar") == 1
    assert failure["pending_count"] == 1 and len(failure["items"]) == 1
    print("Control verificado: tres rutas, memoria, RAG, reintento y descarte de una cita inválida.")
    print("Traza de revisión:", " → ".join(review["trace"]))
    print("Traza de comparación:", " → ".join(compare["trace"]))
    print("Traza de simulación:", " → ".join(practice["trace"]))
    print("Entrada controlada: Fallo persistente. Revisa el guion.")
    print("Causa simulada: el modelo cita informe-99, ausente de los pasajes recuperados.")
    print("Resultado: se conserva el hallazgo con cita válida y se omite el que falla tras reintentar.")


if __name__ == "__main__":
    main()
