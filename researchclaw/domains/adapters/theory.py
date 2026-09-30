"""Theory domain prompt adapter — evidence_method "derived".

Theory papers establish a falsifiable proposition by mathematical
derivation and dialectical argument from a starting framework, not by
code + a runnable experiment (that's the computational path) and not
by archival/textual citation evidence (that's history — see history.py).
"""

from __future__ import annotations

from typing import Any

from researchclaw.domains.prompt_adapter import PromptAdapter, PromptBlocks


class TheoryPromptAdapter(PromptAdapter):
    """Adapter for derivation- and dialectical-argument-based research."""

    def get_code_generation_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        domain = self.domain
        return PromptBlocks(
            compute_budget=domain.compute_budget_guidance or (
                "No compute budget applies — this is a derivation- and "
                "dialectical-argument-based project, not a computational "
                "experiment."
            ),
            dataset_guidance=domain.dataset_guidance or (
                "Evidence is the derivation itself, grounded in the "
                "starting framework's premises and prior results, not a "
                "dataset."
            ),
            code_generation_hints=domain.code_generation_hints or (
                "Code generation is not required for a purely derivation-"
                "based project. If a sub-analysis is genuinely "
                "computational (e.g. numerical verification of a "
                "closed-form result), generate code only for that narrow "
                "sub-analysis and keep the rest of the argument "
                "derivation-based."
            ),
            output_format_guidance=(
                "Output claims and derivation steps to "
                "evidence_summary.json (see verified_registry.py's "
                "from_evidence) rather than a numeric results.json."
            ),
        )

    def get_experiment_design_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(
            experiment_design_context=(
                f"This is a **{self.domain.display_name}** project: the "
                "'experiment' is deriving a falsifiable proposition "
                "mathematically/dialectically from a starting framework, "
                "not running code.\n"
                "Focus on:\n"
                "1. Stating the target proposition and the received/"
                "starting framework it revises or extends.\n"
                "2. Naming the specific premises the derivation depends on.\n"
                "3. At least one ablation-style variant: does the "
                "derivation still go through if a premise/step is dropped "
                "or weakened?\n"
            ),
            statistical_test_guidance=(
                "No statistical tests apply. Instead, verify each "
                "derivation step follows from a declared premise or an "
                "earlier step."
            ),
        )

    def get_result_analysis_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(
            result_analysis_hints=self.domain.result_analysis_hints or (
                "Analysis means walking through the derivation for each "
                "claim, stating whether it is fully established, depends "
                "on an assumption, or has an identified gap — not "
                "statistical hypothesis testing."
            ),
        )

    def get_export_publish_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(preferred_template="generic")
