"""Evol-Instruct: Progressive complexification of training examples.

Implements the Evol-Instruct method to generate diverse, progressively harder
training data. This prevents student models from overfitting to a single
difficulty level or style.

Evolution methods:
- broaden: Make the question more comprehensive (ask for more fields/details)
- deepen: Add constraints, edge cases, multi-hop reasoning
- constrain: Add specific format or scope requirements
- simplify: Create a straightforward version (for difficulty balance)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from synthetic_data_generator.teachers.ollama import OllamaTeacher


class EvolMethod(Enum):
    BROADEN = "broaden"
    DEEPEN = "deepen"
    CONSTRAIN = "constrain"
    SIMPLIFY = "simplify"


# Default weights for each evolution method when randomly selecting
DEFAULT_METHOD_WEIGHTS = {
    EvolMethod.BROADEN: 0.30,
    EvolMethod.DEEPEN: 0.30,
    EvolMethod.CONSTRAIN: 0.25,
    EvolMethod.SIMPLIFY: 0.15,
}


BROADEN_PROMPT = """You are evolving a training example to make it more comprehensive.

ORIGINAL QUESTION: {question}
ORIGINAL ANSWER: {answer}

TASK: Create a BROADER version of this question that asks for MORE related facts at once.
- Instead of asking about a single threshold or date, ask about multiple related values, rules, or conditions.
- The evolved question should require extracting more information from the same source.
- Keep the question realistic and specific to the domain.

Return ONLY a JSON object:
{{"evolved_question": "...", "evolved_answer": "..."}}"""


DEEPEN_PROMPT = """You are evolving a training example to add complexity and edge cases.

ORIGINAL QUESTION: {question}
ORIGINAL ANSWER: {answer}

TASK: Create a DEEPER version of this question that adds:
- Additional constraints or conditions
- Edge cases or exceptions that must be considered
- Multi-step reasoning requirements
- Comparisons between related concepts

The evolved question should be harder to answer correctly and require more careful reasoning.

Return ONLY a JSON object:
{{"evolved_question": "...", "evolved_answer": "..."}}"""


CONSTRAIN_PROMPT = """You are evolving a training example by adding specific constraints.

ORIGINAL QUESTION: {question}
ORIGINAL ANSWER: {answer}

TASK: Create a CONSTRAINED version of this question that adds:
- Specific format requirements (e.g., "list all...", "compare X and Y")
- Scope limitations (e.g., "only from section A", "excluding X")
- Precision requirements (e.g., "with exact values", "including all exceptions")

The evolved question should force more precise and structured extraction.

Return ONLY a JSON object:
{{"evolved_question": "...", "evolved_answer": "..."}}"""


SIMPLIFY_PROMPT = """You are evolving a training example by simplifying it.

ORIGINAL QUESTION: {question}
ORIGINAL ANSWER: {answer}

TASK: Create a SIMPLER version of this question that:
- Asks for fewer facts (a single value, rule, or condition)
- Is more direct and straightforward
- Would be easier for a beginner to answer

This ensures the training data includes examples at all difficulty levels.

Return ONLY a JSON object:
{{"evolved_question": "...", "evolved_answer": "..."}}"""


EVOL_PROMPTS = {
    EvolMethod.BROADEN: BROADEN_PROMPT,
    EvolMethod.DEEPEN: DEEPEN_PROMPT,
    EvolMethod.CONSTRAIN: CONSTRAIN_PROMPT,
    EvolMethod.SIMPLIFY: SIMPLIFY_PROMPT,
}


@dataclass
class EvolvedExample:
    """A training example that has been evolved via Evol-Instruct."""

    original_question: str
    original_answer: str
    evolved_question: str
    evolved_answer: str
    method: EvolMethod
    generation: int = 1  # 1 = first evolution, 2 = evolved from evolved, etc.


class EvolInstruct:
    """Evol-Instruct transformer that progressively complexifies training examples.

    Usage:
        evol = EvolInstruct(teacher=ollama_teacher)
        evolved = evol.evolve(question="What is the max limit?", answer="The max limit is $500.")
        # evolved.evolved_question might be "What are all the limits, thresholds, and
        # approval levels mentioned in this section?"
    """

    def __init__(
        self,
        teacher: OllamaTeacher,
        *,
        temperature: float = 0.6,
        num_predict: int = 4096,
        max_generations: int = 3,
        method_weights: Optional[dict[EvolMethod, float]] = None,
        label_prefix: str = "evol-instruct",
    ) -> None:
        self.teacher = teacher
        self.temperature = temperature
        self.num_predict = num_predict
        self.max_generations = max_generations
        self.method_weights = method_weights or DEFAULT_METHOD_WEIGHTS
        self.label_prefix = label_prefix

    def pick_method(self) -> EvolMethod:
        """Randomly select an evolution method based on configured weights."""
        methods = list(self.method_weights.keys())
        weights = [self.method_weights[m] for m in methods]
        return random.choices(methods, weights=weights, k=1)[0]

    def evolve(
        self,
        question: str,
        answer: str,
        *,
        method: Optional[EvolMethod] = None,
        generation: int = 1,
    ) -> Optional[EvolvedExample]:
        """Evolve a single question-answer pair using the specified or random method.

        Returns None if the teacher fails to produce valid JSON.
        """
        if method is None:
            method = self.pick_method()

        prompt_template = EVOL_PROMPTS[method]
        prompt = prompt_template.format(question=question, answer=answer)

        try:
            result = self.teacher.generate_json(
                prompt,
                temperature=self.temperature,
                num_predict=self.num_predict,
                label=f"{self.label_prefix}/{method.value}",
            )
        except Exception as exc:
            print(f"    Evol-Instruct failed ({method.value}): {exc}")
            return None

        if not isinstance(result, dict):
            print(f"    Evol-Instruct returned non-dict: {type(result)}")
            return None

        evolved_q = str(result.get("evolved_question", "")).strip()
        evolved_a = str(result.get("evolved_answer", "")).strip()
        if not evolved_q or not evolved_a:
            print("    Evol-Instruct returned empty evolved question/answer")
            return None

        return EvolvedExample(
            original_question=question,
            original_answer=answer,
            evolved_question=evolved_q,
            evolved_answer=evolved_a,
            method=method,
            generation=generation,
        )

    def evolve_multi(
        self,
        question: str,
        answer: str,
        *,
        num_evolutions: int = 2,
        methods: Optional[list[EvolMethod]] = None,
    ) -> list[EvolvedExample]:
        """Evolve a question-answer pair multiple times, potentially across generations.

        Generation 1 evolves the original. Generation 2 evolves a generation-1 result, etc.
        Returns all successful evolutions (original is NOT included).
        """
        results: list[EvolvedExample] = []
        current_q, current_a = question, answer

        for gen in range(1, num_evolutions + 1):
            if gen > self.max_generations:
                break

            method = methods[gen - 1] if methods and gen - 1 < len(methods) else None
            evolved = self.evolve(current_q, current_a, method=method, generation=gen)
            if evolved is None:
                break

            results.append(evolved)
            # For next generation, evolve from this result
            current_q = evolved.evolved_question
            current_a = evolved.evolved_answer

        return results

    def evolve_batch(
        self,
        examples: list[dict[str, str]],
        *,
        evolutions_per_example: int = 1,
        max_total: Optional[int] = None,
    ) -> list[EvolvedExample]:
        """Evolve a batch of question-answer examples.

        Each example gets `evolutions_per_example` evolution attempts.
        Returns all successful evolutions.
        """
        all_evolved: list[EvolvedExample] = []
        for ex in examples:
            q = ex.get("question", "")
            a = ex.get("answer", "")
            if not q or not a:
                continue

            evolved_list = self.evolve_multi(q, a, num_evolutions=evolutions_per_example)
            all_evolved.extend(evolved_list)

            if max_total is not None and len(all_evolved) >= max_total:
                all_evolved = all_evolved[:max_total]
                break

        return all_evolved
