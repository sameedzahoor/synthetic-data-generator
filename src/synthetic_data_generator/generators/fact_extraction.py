"""Fact extraction generator — per-chunk fact extraction with Evol-Instruct.

Generates training examples for a model that extracts facts from document
chunks. Each chunk yields complete, partial, ambiguous, and none cases.
Supports shared-query examples (same question across multiple chunks) and
Evol-Instruct complexification of generated questions.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from synthetic_data_generator.generators.base import BaseGenerator
from synthetic_data_generator.teachers.ensemble import TeacherEnsemble
from synthetic_data_generator.teachers.ollama import OllamaTeacher
from synthetic_data_generator.transforms.evol_instruct import EvolInstruct
from synthetic_data_generator.utils import word_count


# ---------------------------------------------------------------------------
# System prompt for the fact extraction student model
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = """You are a fact extraction assistant. Extract ALL facts relevant to the question from the provided excerpt.

Requirements:
- Be exhaustive: do not miss any relevant detail.
- Be precise: do not confuse similar entities, numbers, or references.
- Preserve numeric thresholds/limits exactly as written (e.g. currency values, percentages).
- Cite every factual bullet using [document_name, page_no], choosing page_no from the [PageN] marker where the fact appears. Example: [Policy Manual, 12]. If one bullet or paragraph uses facts from multiple page markers, cite each fact with its own page number.

If nothing in the excerpt is relevant to the question, respond with EXACTLY: "No relevant information found."
"""


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

EXTRACTION_CASE_PROMPT = """You are generating supervised fine-tuning examples for a per-chunk fact extraction model.

The model will be used inside a deep-research RAG pipeline. It receives one retrieved excerpt at a time and must extract only facts relevant to the user's question.

DOCUMENT: "{doc_title}" (domain: {domain})
SOURCE FILE: {source_file}
LANGUAGE: Write questions and assistant responses in {language_full}.

EXCERPT AS THE MODEL WILL SEE IT:
Question: <question>

Excerpt from [{doc_title}, Page {first_page}]:
{chunk_text}

Extract all relevant facts:

Generate exactly 4 extraction examples for THIS ONE EXCERPT:

1. complete — The question is fully answered by this excerpt. The assistant extracts every relevant fact, including numbers, limits, roles, dates, conditions, table rows, and exceptions. Sometimes make this a broad/detail-heavy question that asks for all rules, steps, requirements, exceptions, responsible parties, documents, deadlines, and thresholds covered in the excerpt.
2. partial — The excerpt contains some relevant facts, but not all information needed by the question. The assistant extracts the supported facts and adds a cited bullet or sentence that clearly says what this excerpt does not specify. Sometimes make this a broad/detail-heavy question whose answer needs many fields, where this excerpt only covers some of them.
3. ambiguous — The excerpt contains similar concepts, similar names, or incomplete references where confusion is possible. The assistant extracts only the precise relevant facts and flags the ambiguity without guessing.
4. none — The question is related to business/compliance/procedures but this excerpt has no relevant information. The assistant response must be EXACTLY "No relevant information found."

Output rules:
- assistant_response is the direct output of the extraction assistant, not a final answer to the user.
- For complete, partial, and ambiguous examples, use the format that best preserves the facts: concise markdown bullets for lists/tables, but full paragraphs are allowed when the excerpt contains narrative obligations, procedures, or multi-condition explanations.
- Include at least one detail-heavy question when the excerpt supports it.
- Every factual bullet or factual paragraph must cite [{doc_title}, page_no], using the [PageN] marker where each fact appears but writing only the page number in the citation. Example: [{doc_title}, 12].
- Preserve numeric thresholds/limits exactly as written in the excerpt.
- Do not cite or mention facts that are not in the excerpt.
- For the none example, use exactly: No relevant information found.

Return ONLY a JSON array of 4 objects with this structure:
[
  {{
    "category": "complete|partial|ambiguous|none",
    "question": "...",
    "assistant_response": "..."
  }}
]"""


CHUNK_GENERATION_PROMPT = """You are a document content generator. Generate {num_chunks} realistic document chunks that would appear in a business knowledge base and be returned by a search API.

Topic/Document: "{doc_title}" (domain: {domain})
Language: {language}
Source file: {source_file}

STRICT LENGTH REQUIREMENT: Each JSON string MUST be a long retrieval chunk containing 400-800 words after excluding metadata. Target 2,500-5,500 characters. Never return short 150-300 word excerpts.

Content guidelines:
- Write in {language_full} only.
- Write dense, substantive excerpts from policies, procedures, reports, manuals, contracts, or formal business documents.
- Include specific details: article numbers, section references, dates, percentages, named roles, defined terms, thresholds, limits, approval levels, conditions, exceptions, and evidence requirements.
- Include tables in several chunks using markdown pipe-table format.
- Make chunks internally consistent but not redundant; different chunks should cover related parts of the same document.
- Retrieval chunks are imperfect excerpts: some should start in the middle of an ongoing section or end before a table/procedure fully resolves.
- Do NOT include external metadata headers. Return only raw excerpt text strings.

Return ONLY a JSON array of {num_chunks} strings, one per chunk."""


SHARED_QUERY_PROMPT = """You are creating a realistic user query for a per-chunk fact extraction dataset.

DOCUMENT: "{doc_title}" (domain: {domain})
LANGUAGE: Write the query in {language_full}.

The generated query will be reused against multiple chunks from the same document. Choose a question where:
- At least one chunk is likely to contain complete relevant facts.
- At least one chunk is likely to contain partial or related facts.
- At least one chunk may contain no relevant facts.
- The question should force precise extraction of thresholds, limits, approval levels, roles, dates, conditions, exceptions, or similarly confusable facts.

DOCUMENT CHUNKS:
{formatted_chunks}

Return ONLY this JSON object:
{{"question": "..."}}"""


SHARED_EXTRACTION_PROMPT = """You are generating the ideal assistant response for one per-chunk fact extraction training example.

System instruction the student will see:
{system_prompt}

User message the student will see:
Question: {question}

Excerpt from [{doc_title}, Page {first_page}]:
{chunk_text}

Extract all relevant facts:

Write ONLY the assistant response.

Rules:
- Extract only facts relevant to the question from THIS excerpt.
- Use concise markdown bullets when facts are present.
- Every factual bullet or factual paragraph must cite [{doc_title}, page_no], using the [PageN] marker where each fact appears but writing only the page number in the citation.
- Preserve numeric thresholds/limits exactly as written.
- If the excerpt has related but incomplete information, extract what is supported and explicitly flag what this excerpt does not specify.
- If nothing in this excerpt is relevant, respond exactly: No relevant information found."""


# ---------------------------------------------------------------------------
# Default topic pools
# ---------------------------------------------------------------------------

DEFAULT_TOPICS_EN = [
    ("IT Security Policy", "it_security_policy.pdf", "cybersecurity"),
    ("Employee Handbook", "employee_handbook.pdf", "human resources"),
    ("Anti-Money Laundering Policy", "aml_policy.pdf", "compliance"),
    ("Financial Audit Report", "financial_audit.pdf", "finance"),
    ("Clinical Trial Protocol", "clinical_trial_protocol.pdf", "healthcare"),
    ("Software Architecture Document", "software_architecture.pdf", "software engineering"),
    ("Product Safety Manual", "product_safety_manual.pdf", "manufacturing"),
    ("Insurance Underwriting Guidelines", "insurance_underwriting.pdf", "insurance"),
    ("Environmental Impact Assessment", "environmental_impact.pdf", "environment"),
    ("Legal Service Agreement", "legal_service_agreement.pdf", "legal"),
    ("Data Privacy Policy", "data_privacy_policy.pdf", "data protection"),
    ("Cloud Infrastructure Runbook", "cloud_infra_runbook.pdf", "devops"),
    ("Quality Management System", "quality_management.pdf", "quality assurance"),
    ("Disaster Recovery Plan", "disaster_recovery_plan.pdf", "business continuity"),
    ("Investment Risk Assessment", "investment_risk_assessment.pdf", "finance"),
]

DEFAULT_TOPICS_PTBR = [
    ("Política de Segurança da Informação", "politica_seguranca_informacao.pdf", "segurança cibernética"),
    ("Manual do Colaborador", "manual_colaborador.pdf", "recursos humanos"),
    ("Política de Prevenção à Lavagem de Dinheiro", "politica_pld.pdf", "conformidade"),
    ("Relatório de Auditoria Financeira", "relatorio_auditoria.pdf", "finanças"),
    ("Protocolo de Ensaio Clínico", "protocolo_ensaio_clinico.pdf", "saúde"),
    ("Documento de Arquitetura de Software", "documento_arquitetura.pdf", "engenharia de software"),
    ("Manual de Segurança de Produto", "manual_seguranca_produto.pdf", "manufatura"),
    ("Diretrizes de Subscrição de Seguros", "diretrizes_subscricao.pdf", "seguros"),
    ("Avaliação de Impacto Ambiental", "avaliacao_impacto_ambiental.pdf", "meio ambiente"),
    ("Contrato de Prestação de Serviços", "contrato_prestacao_servicos.pdf", "jurídico"),
    ("Política de Privacidade de Dados", "politica_privacidade_dados.pdf", "proteção de dados"),
    ("Runbook de Infraestrutura em Nuvem", "runbook_infra_nuvem.pdf", "devops"),
    ("Sistema de Gestão da Qualidade", "sistema_gestao_qualidade.pdf", "garantia de qualidade"),
    ("Plano de Recuperação de Desastres", "plano_recuperacao_desastres.pdf", "continuidade de negócios"),
    ("Avaliação de Risco de Investimento", "avaliacao_risco_investimento.pdf", "finanças"),
]


# ---------------------------------------------------------------------------
# Chunk formatting helpers
# ---------------------------------------------------------------------------

def _cut_start_inside_content(text: str) -> str:
    """Simulate a retrieval chunk whose first page continues earlier content."""
    if word_count(text) < 520 or random.random() > 0.7:
        return text
    words = text.split()
    max_drop = min(90, max(35, len(words) - 430))
    drop_words = random.randint(20, max_drop)
    prefix = " ".join(words[:drop_words])
    offset = len(prefix)
    next_space = text.find(" ", offset)
    next_newline = text.find("\n", offset)
    candidates = [pos for pos in (next_space, next_newline) if pos != -1 and pos < offset + 120]
    if candidates:
        offset = min(candidates) + 1
    return text[offset:].lstrip()


def _cut_end_inside_content(text: str) -> str:
    """Simulate a retrieval chunk whose last page continues beyond the excerpt."""
    if word_count(text) < 520 or random.random() > 0.55:
        return text
    words = text.split()
    max_trim = min(90, max(35, len(words) - 430))
    trim_words = random.randint(20, max_trim)
    kept = words[: len(words) - trim_words]
    end = len(" ".join(kept))
    return text[:end].rstrip()


def format_page_span(chunk: str, first_page: int) -> Tuple[str, List[int]]:
    """Format one raw chunk like XLLM output that may span 1-3 pages."""
    text = _cut_end_inside_content(_cut_start_inside_content(chunk.strip()))
    if not text:
        return f"[Page{first_page}]\n", [first_page]

    wc = word_count(text)
    if wc >= 520:
        span = random.choices([1, 2, 3], weights=[3, 52, 45], k=1)[0]
    elif wc >= 340:
        span = random.choices([2, 3], weights=[72, 28], k=1)[0]
    elif wc >= 220:
        span = random.choices([1, 2], weights=[35, 65], k=1)[0]
    else:
        span = 1

    pages = [first_page + i for i in range(span)]
    if span == 1:
        return f"[Page{first_page}]\n{text}", [first_page]

    length = len(text)
    if span == 2:
        cut = max(450, min(length - 350, int(length * random.uniform(0.42, 0.62))))
        segments = [text[:cut].rstrip(), text[cut:].lstrip()]
    else:
        cut1 = max(350, min(length - 900, int(length * random.uniform(0.28, 0.40))))
        cut2 = max(cut1 + 350, min(length - 300, int(length * random.uniform(0.62, 0.76))))
        segments = [text[:cut1].rstrip(), text[cut1:cut2].strip(), text[cut2:].lstrip()]

    parts = []
    for page, segment in zip(pages, segments):
        if segment:
            parts.append(f"[Page{page}]\n{segment}")
    return "\n\n".join(parts), pages


def build_extraction_user_message(
    question: str,
    doc_title: str,
    first_page: int,
    chunk_text: str,
) -> str:
    """Build exactly the user message used by deep-research extraction."""
    return (
        f"Question: {question}\n\n"
        f"Excerpt from [{doc_title}, Page {first_page}]:\n{chunk_text}\n\n"
        "Extract all relevant facts:"
    )


def build_training_example(
    question: str,
    doc_title: str,
    first_page: int,
    chunk_text: str,
    assistant_response: str,
) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {
                "role": "user",
                "content": build_extraction_user_message(
                    question, doc_title, first_page, chunk_text
                ),
            },
            {"role": "assistant", "content": assistant_response},
        ]
    }


def _select_cases_weighted(
    cases: List[Dict[str, str]],
    k: int,
    *,
    none_weight: float,
) -> List[Dict[str, str]]:
    """Prefer extractive categories when picking a subset from the teacher's four cases."""
    pool = [
        c
        for c in cases
        if str(c.get("question", "")).strip() and str(c.get("assistant_response", "")).strip()
    ]
    if not pool:
        return []
    pick_n = min(k, len(pool))
    if pick_n >= len(pool):
        return pool

    non_none = [c for c in pool if str(c.get("category", "")).strip().lower() != "none"]
    if not non_none:
        return random.sample(pool, pick_n)

    out: List[Dict[str, str]] = []
    remaining = list(range(len(pool)))
    for _ in range(pick_n):
        eligible = list(remaining)
        weights: List[float] = []
        for i in eligible:
            cat = str(pool[i].get("category", "")).strip().lower()
            w = none_weight if cat == "none" else 1.0
            weights.append(w)
        chosen_pos = random.choices(range(len(eligible)), weights=weights, k=1)[0]
        idx_pool = eligible[chosen_pos]
        out.append(pool[idx_pool])
        remaining.remove(idx_pool)
    return out


# ---------------------------------------------------------------------------
# FactExtractionGenerator
# ---------------------------------------------------------------------------

class FactExtractionGenerator(BaseGenerator):
    """Generate per-chunk fact extraction training data with Evol-Instruct.

    Features:
    - Synthetic chunk generation from topic pools
    - 4-case taxonomy: complete, partial, ambiguous, none
    - Shared-query examples (same question across multiple chunks)
    - Evol-Instruct complexification of generated questions
    - Multi-page chunk formatting with [PageN] markers
    """

    def __init__(
        self,
        *,
        teacher: TeacherEnsemble,
        output_dir: Path,
        chunk_teacher: Optional[OllamaTeacher] = None,
        topics_en: Optional[List[Tuple[str, str, str]]] = None,
        topics_ptbr: Optional[List[Tuple[str, str, str]]] = None,
        language: str = "both",
        shared_query_examples: int = 4,
        cases_per_chunk: int = 1,
        max_examples_per_batch: int = 8,
        none_case_weight: float = 0.22,
        chunks_per_document: Optional[int] = None,
        enable_evol: bool = True,
        evol_per_batch: int = 2,
        seed: int = 42,
        num_examples: Optional[int] = None,
        num_batches: int = 20,
        parallel_calls: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="fact_extraction",
            teacher=teacher,
            output_dir=output_dir,
            seed=seed,
            num_examples=num_examples,
            num_batches=num_batches,
            parallel_calls=parallel_calls,
            **kwargs,
        )
        self.chunk_teacher = chunk_teacher or teacher.teachers[0]
        self.topics_en = topics_en or DEFAULT_TOPICS_EN
        self.topics_ptbr = topics_ptbr or DEFAULT_TOPICS_PTBR
        self.language = language
        self.shared_query_examples = shared_query_examples
        self.cases_per_chunk = cases_per_chunk
        self.max_examples_per_batch = max_examples_per_batch
        self.none_case_weight = none_case_weight
        self.chunks_per_document = chunks_per_document
        self.enable_evol = enable_evol
        self.evol_per_batch = evol_per_batch

        # Evol-Instruct transformer (uses first teacher)
        self.evol = EvolInstruct(teacher=teacher.teachers[0]) if enable_evol else None

        # Topic ordering state
        self._topic_order_en: List[int] = []
        self._topic_order_ptbr: List[int] = []
        self._pt_cursor = 0
        self._en_cursor = 0

    def _ensure_topic_order(self, topics: List[Tuple[str, str, str]], num_needed: int) -> List[int]:
        """Create deterministic topic order, extending if needed."""
        existing = self._topic_order_en if topics is self.topics_en else self._topic_order_ptbr
        if len(existing) >= num_needed:
            return existing

        need = num_needed - len(existing)
        rng = random.Random(self.seed + 10_007 * len(existing) + len(topics))
        tail: List[int] = []
        while len(tail) < need:
            cycle = list(range(len(topics)))
            rng.shuffle(cycle)
            for idx in cycle:
                tail.append(idx)
                if len(tail) >= need:
                    break

        merged = existing + tail
        if topics is self.topics_en:
            self._topic_order_en = merged
        else:
            self._topic_order_ptbr = merged
        return merged

    def _batch_language(self, batch_idx: int) -> str:
        if self.language == "both":
            return "pt-br" if batch_idx % 2 == 0 else "en"
        return self.language

    def _pick_chunk_count(self) -> int:
        if self.chunks_per_document is not None:
            return max(self.chunks_per_document, 1)
        return random.choices([8, 7, 6, 5, 4, 3], weights=[50, 15, 10, 10, 10, 5], k=1)[0]

    def generate_chunks(
        self,
        doc_title: str,
        source_file: str,
        domain: str,
        language: str,
        num_chunks: int,
    ) -> List[str]:
        """Generate synthetic document chunks via Ollama."""
        language_full = "Brazilian Portuguese" if language == "pt-br" else "English"
        prompt = CHUNK_GENERATION_PROMPT.format(
            num_chunks=num_chunks,
            doc_title=doc_title,
            domain=domain,
            language=language,
            language_full=language_full,
            source_file=source_file,
        )
        chunks = self.chunk_teacher.generate_json(
            prompt,
            temperature=0.7,
            num_predict=24576,
            label="chunk generation",
        )
        if not isinstance(chunks, list) or not all(isinstance(c, str) for c in chunks):
            raise ValueError(f"Expected list of strings, got: {type(chunks)}")
        return chunks

    def generate_extraction_cases(
        self,
        teacher: OllamaTeacher,
        doc_title: str,
        source_file: str,
        domain: str,
        language: str,
        first_page: int,
        chunk_text: str,
    ) -> List[Dict[str, str]]:
        """Generate 4 extraction cases (complete/partial/ambiguous/none) for one chunk."""
        language_full = "Brazilian Portuguese" if language == "pt-br" else "English"
        prompt = EXTRACTION_CASE_PROMPT.format(
            doc_title=doc_title,
            source_file=source_file,
            domain=domain,
            language_full=language_full,
            first_page=first_page,
            chunk_text=chunk_text,
        )
        cases = teacher.generate_json(
            prompt,
            temperature=0.35,
            num_predict=4096,
            label="fact extraction cases",
        )
        if not isinstance(cases, list):
            raise ValueError(f"Expected list of extraction cases, got {type(cases)}")

        valid_cases: List[Dict[str, str]] = []
        for case in cases:
            if not isinstance(case, dict):
                continue
            question = str(case.get("question", "")).strip()
            assistant_response = str(case.get("assistant_response", "")).strip()
            category = str(case.get("category", "")).strip().lower()
            if question and assistant_response:
                valid_cases.append({
                    "category": category,
                    "question": question,
                    "assistant_response": assistant_response,
                })
        return valid_cases

    def generate_shared_query(
        self,
        teacher: OllamaTeacher,
        doc_title: str,
        domain: str,
        language: str,
        chunks_with_pages: List[Tuple[int, List[int], str]],
    ) -> str:
        """Generate a shared query that will be tested against multiple chunks."""
        language_full = "Brazilian Portuguese" if language == "pt-br" else "English"
        formatted_chunks = "\n\n---\n\n".join(
            f"Chunk {i} [Page{first_page}]:\n{chunk_text}"
            for i, (first_page, _pages, chunk_text) in enumerate(chunks_with_pages, 1)
        )
        prompt = SHARED_QUERY_PROMPT.format(
            doc_title=doc_title,
            domain=domain,
            language_full=language_full,
            formatted_chunks=formatted_chunks,
        )
        result = teacher.generate_json(
            prompt,
            temperature=0.4,
            num_predict=1024,
            label="shared query",
        )
        if not isinstance(result, dict) or not str(result.get("question", "")).strip():
            raise ValueError(f"Expected JSON object with question, got: {result!r}")
        return str(result["question"]).strip()

    def generate_shared_extraction(
        self,
        teacher: OllamaTeacher,
        doc_title: str,
        first_page: int,
        chunk_text: str,
        question: str,
    ) -> str:
        """Generate extraction response for a shared query against one chunk."""
        prompt = SHARED_EXTRACTION_PROMPT.format(
            system_prompt=EXTRACTION_SYSTEM,
            question=question,
            doc_title=doc_title,
            first_page=first_page,
            chunk_text=chunk_text,
        )
        return teacher.generate(
            prompt,
            temperature=0.25,
            num_predict=2048,
            label="shared-query extraction",
        ).strip()

    def generate_batch(self, batch_idx: int) -> List[Dict[str, Any]]:
        """Generate one batch of fact extraction examples."""
        lang = self._batch_language(batch_idx)
        topics = self.topics_ptbr if lang == "pt-br" else self.topics_en
        order = self._ensure_topic_order(topics, batch_idx + 2)
        cursor = self._pt_cursor if lang == "pt-br" else self._en_cursor

        if cursor >= len(order):
            print(f"  No more {lang} topics available.")
            return []

        doc_title, source_file, domain = topics[order[cursor]]
        num_chunks = self._pick_chunk_count()
        print(f"[Batch {batch_idx + 1}] {doc_title} ({lang}, {num_chunks} chunks)")

        # Generate synthetic chunks
        chunks = self.generate_chunks(doc_title, source_file, domain, lang, num_chunks)
        chunks_with_pages: List[Tuple[int, List[int], str]] = []
        for chunk in chunks:
            first_page = random.randint(1, 30)
            chunk_text, pages = format_page_span(chunk, first_page)
            chunks_with_pages.append((first_page, pages, chunk_text))

        batch_examples: List[Dict[str, Any]] = []

        # Shared query examples
        if self.shared_query_examples > 0 and chunks_with_pages:
            try:
                shared_question = self.generate_shared_query(
                    self.teacher.teacher_for_index(batch_idx),
                    doc_title, domain, lang, chunks_with_pages,
                )
                shared_limit = min(self.shared_query_examples, len(chunks_with_pages))

                for idx, (first_page, pages, chunk_text) in enumerate(chunks_with_pages[:shared_limit], 1):
                    teacher_model = self.teacher.teacher_for_index(batch_idx + idx)
                    response = self.generate_shared_extraction(
                        teacher_model, doc_title, first_page, chunk_text, shared_question,
                    )
                    category = (
                        "shared_none"
                        if response.strip() == "No relevant information found."
                        else "shared_query"
                    )
                    ex = build_training_example(
                        shared_question, doc_title, first_page, chunk_text, response,
                    )
                    ex["metadata"] = {
                        "category": category,
                        "shared_query": True,
                        "doc_title": doc_title,
                        "source_file": source_file,
                        "domain": domain,
                        "page": first_page,
                        "pages": pages,
                        "chunk_index": idx,
                        "language": lang,
                        "teacher_model": teacher_model.model,
                        "chunk_model": self.chunk_teacher.model,
                    }
                    batch_examples.append(ex)
            except Exception as exc:
                print(f"  Shared query generation failed: {exc}")

        # Per-chunk extraction cases
        for idx, (first_page, pages, chunk_text) in enumerate(chunks_with_pages, 1):
            if len(batch_examples) >= self.max_examples_per_batch:
                break
            teacher_model = self.teacher.teacher_for_index(batch_idx + idx)
            try:
                cases = self.generate_extraction_cases(
                    teacher_model, doc_title, source_file, domain, lang, first_page, chunk_text,
                )
            except Exception as exc:
                print(f"  Chunk {idx} extraction cases failed: {exc}")
                continue

            if self.cases_per_chunk < len(cases):
                selected_cases = _select_cases_weighted(
                    cases, self.cases_per_chunk, none_weight=self.none_case_weight,
                )
            else:
                selected_cases = cases

            for case in selected_cases:
                if len(batch_examples) >= self.max_examples_per_batch:
                    break
                ex = build_training_example(
                    case["question"], doc_title, first_page, chunk_text, case["assistant_response"],
                )
                ex["metadata"] = {
                    "category": case.get("category", ""),
                    "shared_query": False,
                    "doc_title": doc_title,
                    "source_file": source_file,
                    "domain": domain,
                    "page": first_page,
                    "pages": pages,
                    "chunk_index": idx,
                    "language": lang,
                    "teacher_model": teacher_model.model,
                    "chunk_model": self.chunk_teacher.model,
                }
                batch_examples.append(ex)

        # Evol-Instruct complexification
        if self.evol and self.evol_per_batch > 0 and batch_examples:
            evol_count = 0
            for ex in list(batch_examples):
                if evol_count >= self.evol_per_batch:
                    break
                # Extract question and answer from messages format
                messages = ex.get("messages", [])
                user_msg = ""
                assistant_msg = ""
                for msg in messages:
                    if msg.get("role") == "user":
                        content = msg.get("content", "")
                        if content.startswith("Question:"):
                            user_msg = content.split("\n", 1)[0].replace("Question:", "").strip()
                    elif msg.get("role") == "assistant":
                        assistant_msg = msg.get("content", "")

                if not user_msg or not assistant_msg:
                    continue

                evolved = self.evol.evolve(user_msg, assistant_msg)
                if evolved is None:
                    continue

                # Build a new training example from the evolved question
                # Reuse the same chunk context
                user_content = messages[1]["content"] if len(messages) > 1 else ""
                # Replace the question in the user message
                evolved_user_content = user_content.replace(
                    f"Question: {user_msg}", f"Question: {evolved.evolved_question}", 1
                )
                evolved_ex = {
                    "messages": [
                        messages[0],  # system
                        {"role": "user", "content": evolved_user_content},
                        {"role": "assistant", "content": evolved.evolved_answer},
                    ],
                    "metadata": {
                        **ex.get("metadata", {}),
                        "category": f"evol_{evolved.method.value}",
                        "evol_generation": evolved.generation,
                    },
                }
                batch_examples.append(evolved_ex)
                evol_count += 1

        # Advance cursor
        if lang == "pt-br":
            self._pt_cursor += 1
        else:
            self._en_cursor += 1

        return batch_examples
