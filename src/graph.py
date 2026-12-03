import json
import re
from typing import TypedDict

from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError

from .chains import Route, make_chains
from .tools import Passage, citation_errors, retrieve_passages


class AgentState(TypedDict, total=False):
    request: str
    documents: list[Passage]
    route: Route
    passages: list[Passage]
    history: list[dict]
    items: list[dict]
    rejected: list[dict]
    retries: int
    pending_count: int
    trace: list[str]
    verification_errors: list[str]


ROUTE_TERMS = {
    "review": "propósito resultados pruebas método conclusiones limitación claridad repetición",
    "compare": "cambios corrección resultados pruebas limitaciones pendientes",
    "mock_defense": "pregunta decisión técnica resultados metodología limitación",
}


def pending_focus(state: AgentState) -> str:
    request = state["request"]
    if not re.search(r"\b(?:es[ae]|est[aeo]|dich[oa]|anterior|pendiente|otra)\b", request, re.I):
        return ""
    for turn in reversed(state.get("history", [])):
        if turn["ruta"] != "compare":
            continue
        pending = [item["observacion"] for item in turn["hallazgos"]
                   if item["tipo"] in {"pendiente", "parcial"}]
        previous = turn["solicitud"]
        questions = [part.strip() for part in re.split(r"[¿?.!]", previous)
                     if re.search(r"pendiente|sigue|todavía|aún", part, re.I)]
        return " ".join([*questions, *pending]) or previous
    return ""


def context(state: AgentState, passages: list[Passage]) -> dict:
    return {
        "request": state["request"],
        "passages": json.dumps(passages, ensure_ascii=False),
        "focus": pending_focus(state) if state.get("route") == "mock_defense" else "",
        "history": json.dumps(state.get("history", [])[-3:], ensure_ascii=False),
    }


def build_agent(model_name: str = "gemma3:4b", chains=None):
    if chains is None:
        chains = make_chains(model_name)

    def invoke_chain(name: str, inputs: dict):
        try:
            return chains[name].invoke(inputs)
        except ResponseError as exc:
            raise RuntimeError(f"Ollama falló en el paso {name}: {exc}") from exc

    def route_request(state: AgentState):
        decision = invoke_chain("router", {"request": state["request"]})
        return {"route": decision.route, "retries": 0, "pending_count": 0,
                "items": [], "rejected": [], "verification_errors": [], "trace": ["enrutar"]}

    def retrieve(state: AgentState):
        documents = state["documents"]
        draft = " ".join(p["text"] for p in documents if p["role"] == "guion")
        history = " ".join(
            item["observacion"] for turn in state.get("history", [])[-2:]
            for item in turn["hallazgos"]
        )
        query = f"{state['request']} {ROUTE_TERMS[state['route']]} {draft} {history}"
        focus = pending_focus(state) if state["route"] == "mock_defense" else ""
        passages = []
        for role in ("guion", "guion_anterior", "informe", "rubrica", "diapositivas"):
            group = [p for p in documents if p["role"] == role]
            if role == "rubrica" and len(group) <= 4:
                passages.extend(group)
            else:
                focused = retrieve_passages(focus, group, limit=2) if focus else []
                retrieved = retrieve_passages(query, group)
                ranked = {p["id"]: p for p in [*focused, *retrieved]}
                passages.extend(list(ranked.values())[:4])
        return {"passages": passages, "trace": [*state["trace"], "recuperar"]}

    def generate(state: AgentState):
        route = state["route"]
        result = invoke_chain(route, context(state, state["passages"]))
        findings = (
            result["evidencia"].hallazgos + result["claridad"].hallazgos
            if route == "review" else result.hallazgos
        )
        return {
            "items": [finding.model_dump() for finding in findings],
            "trace": [*state["trace"], route],
        }

    def verify(state: AgentState):
        rejected = citation_errors(state["items"], state["passages"], state["route"])
        errors = [error for entry in rejected for error in entry["errores"]]
        return {
            "rejected": rejected,
            "verification_errors": list(dict.fromkeys([*state["verification_errors"], *errors])),
            "trace": [*state["trace"], "verificar"],
        }

    def repair(state: AgentState):
        rejected_items = [entry["item"] for entry in state["rejected"]]
        accepted = [item for item in state["items"] if item not in rejected_items]
        inputs = context(state, state["passages"])
        inputs.update(route=state["route"], rejected=json.dumps(state["rejected"], ensure_ascii=False))
        try:
            limit = len(rejected_items)
            if state["route"] == "mock_defense" and accepted:
                limit = 0
            repairs = (
                invoke_chain(f"repair_{state['route']}", inputs).hallazgos[:limit] if limit else []
            )
        except OutputParserException:
            repairs = []
        return {
            "items": accepted + [finding.model_dump() for finding in repairs],
            "pending_count": len(rejected_items) - len(repairs),
            "retries": state["retries"] + 1,
            "trace": [*state["trace"], "reparar"],
        }

    def respond(state: AgentState):
        rejected_items = [entry["item"] for entry in state["rejected"]]
        accepted = [item for item in state["items"] if item not in rejected_items]
        turn = {"solicitud": state["request"], "ruta": state["route"], "hallazgos": accepted}
        return {
            "items": accepted,
            "pending_count": state["pending_count"] + len(state["rejected"]),
            "history": [*state.get("history", []), turn][-6:],
            "trace": [*state["trace"], "responder"],
        }

    graph = StateGraph(AgentState)
    graph.add_node("enrutar", route_request)
    graph.add_node("recuperar", retrieve)
    for route in ROUTE_TERMS:
        graph.add_node(route, generate)
        graph.add_edge(route, "verificar")
    graph.add_node("verificar", verify)
    graph.add_node("reparar", repair)
    graph.add_node("responder", respond)
    graph.add_edge(START, "enrutar")
    graph.add_edge("enrutar", "recuperar")
    graph.add_conditional_edges("recuperar", lambda s: s["route"], {r: r for r in ROUTE_TERMS})
    graph.add_conditional_edges(
        "verificar", lambda s: "reparar" if s["rejected"] and s["retries"] < 1 else "responder",
        {"reparar": "reparar", "responder": "responder"},
    )
    graph.add_edge("reparar", "verificar")
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=InMemorySaver())
