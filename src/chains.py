import json
import re
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from . import prompts
from .tools import retrieve_passages


Route = Literal["review", "compare", "mock_defense"]

CONFIGURATIONS = {
    "precisa": {"temperature": 0.1, "top_p": 0.90, "top_k": 20},
    "analitica": {"temperature": 0.2, "top_p": 0.90, "top_k": 30},
    "variada": {"temperature": 0.6, "top_p": 0.90, "top_k": 40},
    "creativa": {"temperature": 1.0, "top_p": 0.95, "top_k": 100},
}


class RouteDecision(BaseModel):
    route: Route


class Citation(BaseModel):
    chunk_id: str
    texto: str


ReviewType = Literal["contradiccion", "sin_respaldo", "debilidad", "repeticion", "claridad", "omision"]
CompareType = Literal["corregido", "pendiente", "parcial", "nuevo"]
MockType = Literal["pregunta"]


class Finding(BaseModel):
    tipo: ReviewType | CompareType | MockType
    observacion: str
    sugerencia: str
    citas: list[Citation]


class ReviewFinding(Finding):
    tipo: ReviewType


class MockFinding(Finding):
    tipo: MockType


class Findings(BaseModel):
    hallazgos: list[Finding]


class ReviewFindings(BaseModel):
    hallazgos: list[ReviewFinding]


class ComparisonChoice(BaseModel):
    tipo: CompareType
    observacion: str
    sugerencia: str
    anterior: str
    actual: str


class ComparisonVerdict(BaseModel):
    tipo: Literal["corregido", "pendiente", "parcial"]
    observacion: str
    sugerencia: str


class CompareFindings(BaseModel):
    hallazgos: list[ComparisonChoice]


class MockFindings(BaseModel):
    hallazgos: list[MockFinding] = Field(max_length=1)


ROUTE_SCHEMAS = {
    "review": ReviewFindings,
    "mock_defense": MockFindings,
}


class BaselineResult(Findings):
    route: Route


def model_for(model_name: str, config: str):
    return ChatOllama(
        model=model_name, num_ctx=8192, num_predict=768,
        repeat_last_n=64, repeat_penalty=1.15, **CONFIGURATIONS[config],
    )


def chain(template, llm, schema):
    # Parse known finding types first so the graph can repair route mismatches.
    output_model = Findings if schema in ROUTE_SCHEMAS.values() else schema
    parser = PydanticOutputParser(pydantic_object=output_model)
    if schema is RouteDecision:
        instructions = "Devuelve solo el objeto JSON con el campo route."
    else:
        instructions = (
            "Devuelve un objeto JSON con hallazgos. Cada hallazgo contiene tipo, observacion, "
            "sugerencia y citas. Cada cita contiene chunk_id y texto. Usa frases breves "
            "y evita hallazgos duplicados. Si no hay hallazgos, devuelve una lista vacía."
        )
        if schema is BaselineResult:
            instructions += " Incluye también route en el objeto principal."
    return template.partial(format_instructions=instructions) | llm.bind(
        format=schema.model_json_schema()
    ) | parser


QUESTION_FILLER = set(
    "a al con cuál qué cuales cómo de del el en es la las lo los por se si un una y "
    "corrigió corrige corregido corregida arregló sigue pendiente afirmación sobre".split()
)


def compare_question(question, passages, judge, config):
    words = re.findall(r"[^\W_]+", question.lower())
    query = " ".join(word for word in words if word not in QUESTION_FILLER)
    before = retrieve_passages(query, [p for p in passages if p["role"] == "guion_anterior"], 1)
    after = retrieve_passages(query, [p for p in passages if p["role"] == "guion"], 1)
    if not before or not after:
        return None

    old, new = before[0], after[0]
    old_sentences = re.split(r"(?<=[.!?])\s+", old["text"])
    new_sentences = re.split(r"(?<=[.!?])\s+", new["text"])
    ranked_before = retrieve_passages(query, [{**old, "text": text} for text in old_sentences], 1)
    ranked_after = retrieve_passages(query, [{**new, "text": text} for text in new_sentences], 1)
    old_focus = ranked_before[0]["text"] if ranked_before else old["text"]
    new_focus = ranked_after[0]["text"] if ranked_after else new["text"]

    if old_focus == new_focus:
        verdict = ComparisonVerdict(
            tipo="pendiente",
            observacion=f"El punto consultado se mantiene sin cambios: «{new_focus}»",
            sugerencia="Revisa si la afirmación necesita respaldo o una corrección antes de la defensa.",
        )
        old, new = {**old, "text": old_focus}, {**new, "text": new_focus}
    else:
        report = [p for p in passages if p["role"] == "informe"]
        reference = retrieve_passages(f"{query} {old_focus} {new_focus}", report, 2)
        verdict = judge.invoke({
            "question": question, "before": old["text"], "after": new["text"],
            "reference": "\n".join(p["text"] for p in reference),
        }, config)

    cites = [Citation(chunk_id=p["id"], texto=p["text"]) for p in (old, new)]
    return Finding(**verdict.model_dump(), citas=cites)


def comparison_chain(template, llm):
    parser = PydanticOutputParser(pydantic_object=CompareFindings)
    verdict_parser = PydanticOutputParser(pydantic_object=ComparisonVerdict)
    judge = prompts.COMPARE_QUESTION | llm.bind(format=ComparisonVerdict.model_json_schema()) | verdict_parser
    prompt = template.partial(format_instructions=(
        "Cada objeto en hallazgos contiene tipo, observacion, sugerencia, anterior y actual. "
        "En anterior selecciona un ID de guion_anterior. Solo para tipo nuevo usa una cadena "
        "vacía en anterior. En actual selecciona un ID de guion. En esos dos campos escribe "
        "solo los IDs. El programa añadirá las citas textuales."
    ))

    def compare(inputs, config):
        passages = json.loads(inputs["passages"])
        old_passages = {p["id"]: p["text"] for p in passages if p["role"] == "guion_anterior"}
        new_passages = {p["id"]: p["text"] for p in passages if p["role"] == "guion"}
        if not old_passages or not new_passages:
            return Findings(hallazgos=[])
        questions = re.findall(r"¿([^?]+)\?", inputs["request"])
        status_questions = [
            question for question in questions
            if re.search(r"\b(?:corrigi[oó]|corrige|corregid[oa]|arregl[oó]|sigue|pendiente)\b", question, re.I)
        ]
        if questions and len(status_questions) == len(questions) and "rejected" not in inputs:
            results = [compare_question(question, passages, judge, config) for question in status_questions]
            if all(item is not None for item in results):
                return Findings(hallazgos=results)
        schema = CompareFindings.model_json_schema()
        properties = schema["$defs"]["ComparisonChoice"]["properties"]
        properties["anterior"]["enum"] = ["", *old_passages]
        properties["actual"]["enum"] = list(new_passages)
        candidates = (prompt | llm.bind(format=schema) | parser).invoke(inputs, config)
        findings = []
        for item in candidates.hallazgos:
            cites = []
            if item.anterior or item.tipo != "nuevo":
                cites.append(Citation(chunk_id=item.anterior, texto=old_passages.get(item.anterior, "")))
            cites.append(Citation(chunk_id=item.actual, texto=new_passages.get(item.actual, "")))
            findings.append(Finding(tipo=item.tipo, observacion=item.observacion,
                                    sugerencia=item.sugerencia, citas=cites))
        return Findings(hallazgos=findings)

    return RunnableLambda(compare)


def make_router(model_name: str, strategy: str = "few-shot", config: str = "precisa"):
    return chain(prompts.router_prompt(strategy), model_for(model_name, config), RouteDecision)


def make_chains(model_name: str):
    precise = model_for(model_name, "precisa")
    analytical = model_for(model_name, "analitica")
    return {
        "router": make_router(model_name),
        "review": RunnableParallel(
            evidencia=chain(prompts.EVIDENCE, analytical, ReviewFindings),
            claridad=chain(prompts.CLARITY, analytical, ReviewFindings),
        ),
        "compare": comparison_chain(prompts.COMPARE, analytical),
        "repair_compare": comparison_chain(prompts.REPAIR, precise),
        "mock_defense": chain(prompts.MOCK_DEFENSE, model_for(model_name, "variada"), MockFindings),
        **{f"repair_{route}": chain(prompts.REPAIR, precise, schema)
           for route, schema in ROUTE_SCHEMAS.items()},
        "baseline": chain(prompts.BASELINE, analytical, BaselineResult),
    }
