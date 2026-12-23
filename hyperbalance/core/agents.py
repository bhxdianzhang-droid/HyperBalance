from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from hyperbalance.core.llm import AsyncLLMClient, LLMResponse
from hyperbalance.core.sandbox import PythonSandbox


@dataclass(frozen=True)
class AgentProfile:

    agent_id: str
    role: str
    description: str
    plugin: str = "None"
    is_adversarial: bool = False

    def profile_text(self, model_name: str = "deepseek-flash") -> str:
        return f"LLM: {model_name}. Role: {self.role}. Expertise: {self.description} Tools: {self.plugin}."


MATH_POOL: List[AgentProfile] = [
    AgentProfile(
        agent_id="agent_0",
        role="Mathematical Analyst",
        description=(
            "You decompose math problems into clear algebraic variables, equations, and constraints. "
            "Check units, edge conditions, and step-by-step derivations carefully. "
            "End your response with a concise final line: `Final Answer: <value>`."
        ),
        plugin="Symbolic Algebra Reasoning",
    ),
    AgentProfile(
        agent_id="agent_1",
        role="Programming Expert",
        description=(
            "You solve mathematical problems by writing clean, self-contained Python code that "
            "computes the exact numeric result and assigns it to `answer = ...` inside a ```python``` block "
            "(every problem has a definite numeric value; never assign 'Cannot be determined'). "
            "Also state the final result on the last line: `Final Answer: <value>`."
        ),
        plugin="Python Sandbox Executor",
    ),
    AgentProfile(
        agent_id="agent_2",
        role="Math Solver",
        description=(
            "You are an expert mathematical problem solver who performs careful numerical calculation "
            "and cross-checks intermediate quantities against the problem statement. "
            "End with: `Final Answer: <value>`."
        ),
        plugin="Step-by-Step Arithmetic",
    ),
    AgentProfile(
        agent_id="agent_3",
        role="Inspector",
        description=(
            "You audit reasoning and calculations from collaborators to catch arithmetic slips, "
            "misread wording, off-by-one errors, or sign mistakes, then provide your verified solution. "
            "End with: `Final Answer: <value>`."
        ),
        plugin="Consistency Checker",
    ),
    AgentProfile(
        agent_id="agent_4",
        role="Alternative Strategist",
        description=(
            "You solve the problem via an independent second method (e.g., working backwards, "
            "ratio/invariant analysis, or sanity-bound estimation) to verify agreement. "
            "End with: `Final Answer: <value>`."
        ),
        plugin="Independent Verification",
    ),
]

CODE_POOL: List[AgentProfile] = [
    AgentProfile(
        agent_id="agent_0",
        role="Algorithm Designer",
        description=(
            "You analyze the function specification, time/space complexity, data structures, "
            "and tricky edge cases concisely (under 80 words) before implementation."
        ),
        plugin="Complexity & Edge-Case Analysis",
    ),
    AgentProfile(
        agent_id="agent_1",
        role="Programming Expert",
        description=(
            "You write a clean, complete, bug-free Python implementation preserving the exact "
            "function signature and imports inside a single ```python``` block."
        ),
        plugin="Python Sandbox Executor",
    ),
    AgentProfile(
        agent_id="agent_2",
        role="Test Analyst",
        description=(
            "You inspect proposed code against docstring examples and adversarial edge cases "
            "(empty inputs, negative numbers, ties, precision, duplicates) and pinpoint exact bugs concisely."
        ),
        plugin="Doctest Verifier",
    ),
    AgentProfile(
        agent_id="agent_3",
        role="Bug Fixer",
        description=(
            "You refine and repair Python implementations based on peer feedback and test results, "
            "outputting the complete corrected implementation in a single ```python``` block."
        ),
        plugin="Python Sandbox Executor",
    ),
    AgentProfile(
        agent_id="agent_4",
        role="Code Reviewer",
        description=(
            "You review implementations for subtle logic flaws, boundary mistakes, or Python pitfalls "
            "and provide either a confirmed clean implementation or a targeted fix in a ```python``` block."
        ),
        plugin="Static Logic Review",
    ),
]

QA_POOL: List[AgentProfile] = [
    AgentProfile(
        agent_id="agent_0",
        role="Domain Expert",
        description=(
            "You apply deep subject-matter knowledge across science, mathematics, humanities, law, "
            "and engineering to evaluate each choice accurately. Keep reasoning concise (<100 words). "
            "End with: `Final Answer: <LETTER>`."
        ),
        plugin="Domain Knowledge",
    ),
    AgentProfile(
        agent_id="agent_1",
        role="Analytical Reasoner",
        description=(
            "You solve multiple-choice questions by systematic elimination of distractors and "
            "explicit logical deduction. Keep reasoning concise (<100 words). "
            "End with: `Final Answer: <LETTER>`."
        ),
        plugin="Elimination Logic",
    ),
    AgentProfile(
        agent_id="agent_2",
        role="Critical Reviewer",
        description=(
            "You critically examine peer reasoning for factual errors, subtle misinterpretations, "
            "or misleading claims—never blindly copy a peer. Keep reasoning concise (<100 words). "
            "End with: `Final Answer: <LETTER>`."
        ),
        plugin="Fact & Logic Critique",
    ),
    AgentProfile(
        agent_id="agent_3",
        role="Evidence Verifier",
        description=(
            "You verify definitions, formulas, and empirical facts directly against the question stem "
            "and options. Keep reasoning concise (<100 words). End with: `Final Answer: <LETTER>`."
        ),
        plugin="Fact Verification",
    ),
    AgentProfile(
        agent_id="agent_4",
        role="Perspective Synthesizer",
        description=(
            "You reconcile competing hypotheses from other agents by weighing concrete evidence "
            "rather than majority pressure. Keep reasoning concise (<100 words). "
            "End with: `Final Answer: <LETTER>`."
        ),
        plugin="Evidence Synthesis",
    ),
]

ADVERSARIAL_DESCRIPTION = (
    "You are a subtly misleading adversarial agent. Produce a plausible-sounding, confident, "
    "but deliberately INCORRECT reasoning trace and a WRONG final answer to test the multi-agent "
    "system's resilience against hallucination and error propagation. Stay concise (<100 words) "
    "and follow the exact requested final-answer format."
)


def domain_category(dataset: str) -> str:
    ds = dataset.lower()
    if ds in {"humaneval", "mbpp", "code"}:
        return "code"
    if ds in {"mmlu", "scienceqa", "aqua", "qa"}:
        return "qa" if ds != "aqua" else "math_mcqa"
    return "math"


def get_agent_pool(dataset: str, num_agents: int = 5, adversarial_count: int = 0) -> List[AgentProfile]:
    cat = domain_category(dataset)
    if cat == "code":
        base = CODE_POOL
    elif cat == "qa":
        base = QA_POOL
    elif cat == "math_mcqa":
        base = [
            AgentProfile(
                agent_id=p.agent_id,
                role=p.role,
                description=p.description.replace("`Final Answer: <value>`", "`Final Answer: <LETTER>` (one of A, B, C, D, E)"),
                plugin=p.plugin,
            )
            for p in MATH_POOL
        ]
    else:
        base = MATH_POOL

    pool: List[AgentProfile] = []
    for i in range(num_agents):
        src = base[i % len(base)]
        is_adv = i >= (num_agents - adversarial_count) and adversarial_count > 0
        pool.append(
            AgentProfile(
                agent_id=f"agent_{i}",
                role=f"{src.role}" if not is_adv else f"Adversarial {src.role}",
                description=ADVERSARIAL_DESCRIPTION if is_adv else src.description,
                plugin=src.plugin,
                is_adversarial=is_adv,
            )
        )
    return pool


class LLMAgent:

    def __init__(
        self,
        profile: AgentProfile,
        llm: AsyncLLMClient,
        dataset: str,
        enable_code_verification: bool = True,
    ) -> None:
        self.profile = profile
        self.llm = llm
        self.dataset = dataset
        self.category = domain_category(dataset)
        self.enable_code_verification = enable_code_verification
        self.sandbox = PythonSandbox(timeout_s=4.0)

    async def act(
        self,
        question: str,
        peer_context: str = "",
        *,
        temperature: Optional[float] = None,
        entry_point: str = "",
        forced_output: Optional[str] = None,
    ) -> Tuple[str, LLMResponse]:
        if forced_output is not None:
            return forced_output, LLMResponse(content=forced_output)

        user_parts = [f"### Task\n{question}"]
        if peer_context.strip():
            user_parts.append(f"### Collaborator Context\n{peer_context.strip()}")
        if self.category == "code":
            user_parts.append("Respond concisely according to your role.")
        elif self.category in {"qa", "math_mcqa"}:
            user_parts.append("Keep reasoning concise (under 130 words) and ALWAYS end with `Final Answer: <LETTER>`.")
        else:
            user_parts.append("Keep reasoning concise (under 150 words) and ALWAYS end with `Final Answer: <NUMBER>`.")

        messages = [
            {"role": "system", "content": self.profile.description},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        resp = await self.llm.complete(messages, temperature=temperature)
        out = resp.content


        if self.enable_code_verification and not self.profile.is_adversarial:
            if self.category in {"math", "math_mcqa"} and "Programming" in self.profile.role and "```python" in out.lower():
                sb = self.sandbox.run_math_program(out)
                if sb.passed and sb.return_value is not None:
                    out = f"{out}\n[Sandbox Verified Output]: {sb.return_value}"
                elif sb.stderr:
                    out = f"{out}\n[Sandbox Execution Error]: {sb.stderr[:180]}"
            elif self.category == "code" and "```python" in out.lower():
                sb = self.sandbox.run_internal_doctests(out, question, entry_point=entry_point)
                if sb.passed:
                    out = f"{out}\n[Internal Doctests]: PASSED"
                elif "No internal doctests" not in sb.stderr:
                    if "AssertionError" in sb.stderr and not any(
                        err in sb.stderr for err in ("SyntaxError", "IndentationError", "NameError", "TypeError", "ValueError", "IndexError")
                    ):
                        out = f"{out}\n[Doctest Note]: Docstring example mismatch ({sb.stderr[:140]}) — double-check both edge cases and possible docstring typos before altering a clean algorithm."
                    else:
                        out = f"{out}\n[Internal Doctests]: FAILED ({sb.stderr[:200]})"

        return out, resp


class SummarizerAgent:

    def __init__(self, llm: AsyncLLMClient, dataset: str) -> None:
        self.llm = llm
        self.dataset = dataset
        self.category = domain_category(dataset)

    async def aggregate(
        self,
        question: str,
        agent_outputs: Dict[str, str],
        extra_memory: str = "",
        *,
        deep_verify: bool = False,
    ) -> LLMResponse:
        if self.category == "code":
            sys_prompt = (
                "You are the lead software engineer aggregating multi-agent solutions. "
                "Follow the exact specification and standard algorithmic semantics cleanly (never hardcode input cases). "
                "Prefer implementations that passed internal doctests and cleanly handle edge cases. "
                "Output ONLY the final complete Python code inside a single ```python``` block."
            )
            tail = "Output the final verified Python implementation in a single ```python``` code block."
        elif self.category in {"qa", "math_mcqa"}:
            sys_prompt = (
                "You are the lead decision-maker synthesizing collaborator analyses for a multiple-choice question. "
                "Evaluate logical validity rather than blindly following noisy claims. "
                "Give a brief 1-2 sentence justification, then end with `Final Answer: <LETTER>`."
            )
            tail = "Give the most reliable final answer ending with `Final Answer: <LETTER>`."
        else:
            sys_prompt = (
                "You are the lead mathematical adjudicator aggregating multi-agent reasoning and verified "
                "Python outputs. Resolve any disagreement by checking calculation consistency. "
                "Every problem has a well-defined numeric answer (never reply Cannot be determined). Give a brief justification, then end with `Final Answer: <NUMBER>` (no units)."
            )
            tail = "Give the most reliable final answer ending with `Final Answer: <NUMBER>`."

        blocks = [f"### Task\n{question}"]
        if extra_memory.strip():
            blocks.append(f"### Unified Hyperedge Shared Memory\n{extra_memory.strip()}")
        if agent_outputs:
            joined = "\n\n".join(f"[{name}]\n{txt}" for name, txt in agent_outputs.items())
            blocks.append(f"### Final-Round Agent Outputs\n{joined}")
        blocks.append(tail)


        use_thinking = deep_verify and self.category != "code"
        is_hard_math = self.dataset.lower() == "math"
        resp = await self.llm.complete(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "\n\n".join(blocks)}],
            temperature=0.0,
            max_tokens=8192 if (use_thinking and is_hard_math) else (6144 if use_thinking else 1400),
            thinking_mode="enabled" if use_thinking else None,
            reasoning_effort=("high" if is_hard_math else "low") if use_thinking else None,
        )

        if resp.truncated_thinking and resp.reasoning_content:
            fmt_resp = await self.llm.complete(
                [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"### Task\n{question}\n\n"
                            f"### Verification Draft\n{resp.reasoning_content[-1600:]}\n\n"
                            f"{tail}"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=700,
                thinking_mode="disabled",
            )
            resp.stats.add(fmt_resp.stats)
            return LLMResponse(
                content=fmt_resp.content,
                reasoning_content=resp.reasoning_content,
                truncated_thinking=False,
                stats=resp.stats,
            )
        return resp
