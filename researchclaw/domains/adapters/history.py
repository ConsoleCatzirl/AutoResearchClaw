"""History domain prompt adapter — evidence_method "historic".

History papers test a falsifiable claim against archival and documentary
evidence (close reading, primary-source citation), not by code + a runnable
experiment, and not by mathematical derivation (that's theory — see
theory.py).
"""

from __future__ import annotations

from typing import Any

from researchclaw.domains.prompt_adapter import PromptAdapter, PromptBlocks


class HistoryPromptAdapter(PromptAdapter):
    """Adapter for archival/textual-evidence-based research."""

    def get_code_generation_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        domain = self.domain
        return PromptBlocks(
            compute_budget=domain.compute_budget_guidance or (
                "No compute budget applies — this is an argument- and "
                "documentary-evidence-based project, not a computational "
                "experiment."
            ),
            dataset_guidance=domain.dataset_guidance or (
                "Evidence comes from primary and secondary sources, not a "
                "dataset. Cite every quotation or document with a precise "
                "locator."
            ),
            code_generation_hints=domain.code_generation_hints or (
                "Code generation is not required for a purely archival/"
                "argumentative project. If a sub-analysis is genuinely "
                "computational (e.g. quantitative history, network "
                "analysis of correspondence), generate code only for that "
                "narrow sub-analysis and keep the rest of the evidence-"
                "gathering documentary."
            ),
            output_format_guidance=(
                "Output evidence and claims to evidence_summary.json (see "
                "verified_registry.py's from_evidence) rather than a numeric "
                "results.json."
            ),
        )

    def get_experiment_design_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(
            experiment_design_context=(
                f"This is a **{self.domain.display_name}** project: the "
                "'experiment' is gathering archival/documentary evidence "
                "for or against a falsifiable claim, not running code.\n"
                "Focus on:\n"
                "1. Stating the thesis and the received/consensus account "
                "it revises.\n"
                "2. Naming the specific documents/passages that would need "
                "to say something different for the thesis to fail.\n"
                "3. At least one ablation-style variant: does the thesis "
                "survive excluding a disputed document/source?\n"
            ),
            statistical_test_guidance=(
                "No statistical tests apply. Instead, weigh the evidence "
                "for and against the claim and state the strongest "
                "counter-account."
            ),
        )

    def get_result_analysis_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(
            result_analysis_hints=self.domain.result_analysis_hints or (
                "Analysis means weighing the documentary evidence for and "
                "against the thesis, evaluating the strongest counter-"
                "account, and stating what the evidence establishes versus "
                "merely suggests — not statistical hypothesis testing."
            ),
        )

    def get_export_publish_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        return PromptBlocks(preferred_template="generic")
