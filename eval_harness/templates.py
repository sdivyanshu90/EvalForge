"""Prompt templating helpers.

Prompt wording is part of the experiment, not an implementation detail. A small,
explicit templating layer makes prompt variants reproducible, comparable, and easy
to evolve from zero-shot baselines to few-shot or chain-of-thought prompts.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, StrictUndefined, meta

from eval_harness.types import EvalSample

ALLOWED_TEMPLATE_VARIABLES = {
    "sample",
    "few_shot_examples",
    "input_text",
    "expected_output",
    "metadata",
    "tags",
    "cot_suffix",
    "xml_output_tag",
    "xml_response_instructions",
    "few_shot_count",
}
DEFAULT_COT_SUFFIX = "Reason step by step. End the final line with 'The answer is <value>.'."
DEFAULT_XML_OUTPUT_TAG = "response"


class PromptTemplate:
    """Jinja-based prompt template wrapper with built-in eval-oriented features."""

    ZERO_SHOT_QA = """You are a careful assistant. Answer the question directly and clearly.\n\nQuestion: {{ sample.input }}\nAnswer:"""
    FEW_SHOT_QA = """You are a careful assistant. Learn from the examples and answer the final question.\n{% for example in few_shot_examples %}\nExample {{ loop.index }}\nQuestion: {{ example.input }}\nAnswer: {{ example.expected_output }}\n{% endfor %}\nFinal question: {{ sample.input }}\nAnswer:"""
    CHAIN_OF_THOUGHT = """You are a careful reasoning assistant. {{ cot_suffix }}\n\nProblem: {{ sample.input }}\nWork your reasoning before the final answer."""
    SUMMARIZATION = """Summarize the following document in 2 to 3 sentences. Focus on the central claim, major evidence, and any caveats.\n\nDocument:\n{{ sample.input }}\n\n{{ xml_response_instructions }}"""
    CLASSIFICATION = """Classify the input according to the instruction in metadata. Return only the label.\n\nInstruction: {{ metadata.get('instruction', 'Return the best matching label.') }}\nInput: {{ sample.input }}\nLabel:"""

    def __init__(
        self,
        template_source: str | Path,
        *,
        template_name: str | None = None,
        few_shot_count: int = 0,
        chain_of_thought: bool = False,
        xml_output_tag: str | None = None,
    ) -> None:
        """Initialize the prompt template.

        Args:
            template_source: Inline template string or path to a `.jinja2` file.
            template_name: Optional logical template name.
            few_shot_count: Maximum number of few-shot examples to render.
            chain_of_thought: Whether to inject the chain-of-thought suffix.
            xml_output_tag: Optional XML output tag for structured responses.

        Returns:
            None.

        Raises:
            ValueError: If the template fails validation.

        Example:
            >>> template = PromptTemplate(PromptTemplate.ZERO_SHOT_QA, template_name="zero-shot")
            >>> template.name
            'zero-shot'
        """

        self._environment = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        self.few_shot_count = few_shot_count
        self.chain_of_thought = chain_of_thought
        self.xml_output_tag = xml_output_tag

        is_likely_path = isinstance(template_source, Path) or (
            isinstance(template_source, str)
            and "\n" not in template_source
            and len(template_source) < 240
        )
        candidate_path = Path(template_source) if is_likely_path else None
        if candidate_path is not None and candidate_path.exists() and candidate_path.suffix == ".jinja2":
            self.path = candidate_path
            self.template_source = candidate_path.read_text(encoding="utf-8")
            self.name = template_name or candidate_path.stem
        else:
            self.path = None
            self.template_source = str(template_source)
            self.name = template_name or "inline-template"

        self.validate()
        self._template = self._environment.from_string(self.template_source)

    def validate(self) -> set[str]:
        """Validate the Jinja template and return the referenced variables.

        Returns:
            Set of referenced variable names.

        Raises:
            ValueError: If unsupported variables are referenced or the template ignores sample input.

        Example:
            >>> PromptTemplate(PromptTemplate.ZERO_SHOT_QA).validate() >= {"sample"}
            True
        """

        parsed = self._environment.parse(self.template_source)
        undeclared = meta.find_undeclared_variables(parsed)
        unsupported = undeclared - ALLOWED_TEMPLATE_VARIABLES
        if unsupported:
            raise ValueError(f"Unsupported template variables in {self.name}: {sorted(unsupported)}")
        if "sample" not in undeclared and "input_text" not in undeclared:
            raise ValueError("Prompt templates must reference `sample` or `input_text` to include the task input.")
        return undeclared

    def render(
        self,
        sample: EvalSample,
        few_shot_examples: list[EvalSample] | None = None,
    ) -> str:
        """Render the template for a sample.

        Args:
            sample: Sample being evaluated.
            few_shot_examples: Optional support examples used in few-shot prompting.

        Returns:
            Rendered prompt string.

        Example:
            >>> sample = EvalSample(id="1", input="What is 2+2?", expected_output="4", metadata={}, tags=[])
            >>> "What is 2+2?" in PromptTemplate(PromptTemplate.ZERO_SHOT_QA).render(sample)
            True
        """

        selected_examples = list(few_shot_examples or [])
        if self.few_shot_count > 0:
            selected_examples = selected_examples[: self.few_shot_count]

        output_tag = self.xml_output_tag or DEFAULT_XML_OUTPUT_TAG
        context = {
            "sample": sample,
            "few_shot_examples": selected_examples,
            "input_text": sample.input,
            "expected_output": sample.expected_output,
            "metadata": sample.metadata,
            "tags": sample.tags,
            "few_shot_count": self.few_shot_count,
            "cot_suffix": DEFAULT_COT_SUFFIX if self.chain_of_thought else "Answer succinctly.",
            "xml_output_tag": output_tag,
            "xml_response_instructions": (
                f"Return your answer inside <{output_tag}>...</{output_tag}> tags after writing the summary."
            ),
        }
        return self._template.render(**context).strip()

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        few_shot_count: int = 0,
        chain_of_thought: bool = False,
        xml_output_tag: str | None = None,
    ) -> "PromptTemplate":
        """Construct a template directly from a file path.

        Args:
            path: Path to a `.jinja2` template file.
            few_shot_count: Maximum number of few-shot examples.
            chain_of_thought: Whether to inject the chain-of-thought suffix.
            xml_output_tag: Optional XML output tag.

        Returns:
            A configured prompt template instance.

        Example:
            >>> PromptTemplate.from_file("/home/somu/EvalForge/templates/math_cot.jinja2", few_shot_count=1, chain_of_thought=True).name
            'math_cot'
        """

        return cls(
            path,
            few_shot_count=few_shot_count,
            chain_of_thought=chain_of_thought,
            xml_output_tag=xml_output_tag,
        )


__all__ = ["DEFAULT_COT_SUFFIX", "DEFAULT_XML_OUTPUT_TAG", "PromptTemplate"]
