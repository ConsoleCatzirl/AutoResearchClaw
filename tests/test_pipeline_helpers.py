"""Pipeline helper functions: YAML repair."""

from __future__ import annotations

import pytest


class TestYamlScalarRepair:
    def test_partial_quoted_list_item_is_requoted(self) -> None:
        import yaml

        from researchclaw.pipeline._helpers import _repair_partial_quoted_scalars

        text = 'queries:\n  - "graph attention" sparse Smith\n  - "ok"'
        with pytest.raises(yaml.YAMLError):
            yaml.safe_load(text)
        parsed = yaml.safe_load(_repair_partial_quoted_scalars(text))
        assert parsed["queries"] == ['graph attention sparse Smith', "ok"]

    def test_unquoted_colon_scalar_is_quoted(self) -> None:
        import yaml

        from researchclaw.pipeline._helpers import _repair_unquoted_colon_scalars

        text = "items:\n  - topic: markers (type: ignore, TODO)\n  - name: plain"
        with pytest.raises(yaml.YAMLError):
            yaml.safe_load(text)
        parsed = yaml.safe_load(_repair_unquoted_colon_scalars(text))
        assert parsed["items"][0]["topic"] == "markers (type: ignore, TODO)"
        assert parsed["items"][1]["name"] == "plain"

    def test_already_quoted_and_flow_values_are_untouched(self) -> None:
        from researchclaw.pipeline._helpers import _repair_unquoted_colon_scalars

        text = 'a: "x: y"\nb: [1, 2]\nc: {k: v}'
        assert _repair_unquoted_colon_scalars(text) == text
