import json
import pytest

from brain.decision_parser import DecisionParser


def test_parse_valid_json_and_markdown_fences():
    parser = DecisionParser()
    payload = {
        "actions": [
            {
                "parameter": "batch_size",
                "change": "decrease",
                "value": 2,
                "confidence": 1.4,
                "reason": "reduce VRAM pressure",
            },
            {
                "parameter": "precision",
                "change": "set",
                "value": "fp16",
                "confidence": -0.2,
                "reason": "cut memory footprint",
            },
        ],
        "strategy": "stabilize memory",
        "risk_level": "low",
        "expected_impact": "unknown_impact",
        "should_apply": True,
    }
    raw = f"Analise concluida:\n```json\n{json.dumps(payload)}\n```\nFim."
    decision = parser.parse(raw, current_state={"vram_percent": 75, "ram_percent": 55})

    assert decision.should_apply is True
    assert decision.expected_impact == "balanced"
    assert len(decision.actions) == 2
    assert decision.actions[0].value == 2.0
    assert decision.actions[0].confidence == 1.0
    assert decision.actions[1].value == "fp16"
    assert decision.actions[1].confidence == 0.0


def test_parse_extracts_embedded_json_object():
    parser = DecisionParser()
    raw = 'Resposta: {"actions":[],"strategy":"hold","risk_level":"medium","expected_impact":"stability","should_apply":false} obrigado'
    decision = parser.parse(raw)
    assert decision.strategy == "hold"
    assert decision.should_apply is False


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not json at all",
        '{"actions": []}',
        '{"actions": [], "strategy": "x", "risk_level": "extreme", "expected_impact": "balanced", "should_apply": false}',
        '{"actions": "not-a-list", "strategy": "x", "risk_level": "low", "expected_impact": "balanced", "should_apply": false}',
    ],
)
def test_parse_rejects_malformed_or_invalid_structure(bad_raw):
    parser = DecisionParser()
    with pytest.raises(DecisionParser.ParseError):
        parser.parse(bad_raw)


def test_sanity_checks_block_unsafe_batch_increase():
    parser = DecisionParser()
    raw = json.dumps(
        {
            "actions": [
                {
                    "parameter": "batch_size",
                    "change": "increase",
                    "value": 2,
                    "confidence": 0.9,
                    "reason": "push throughput",
                }
            ],
            "strategy": "scale up",
            "risk_level": "low",
            "expected_impact": "performance",
            "should_apply": True,
        }
    )

    hot_vram = parser.parse(raw, current_state={"vram_percent": 94, "ram_percent": 50})
    assert hot_vram.should_apply is False
    assert any("BLOQUEADO" in w for w in hot_vram.warnings)

    hot_ram = parser.parse(raw, current_state={"vram_percent": 60, "ram_percent": 89})
    assert hot_ram.should_apply is False
    assert any("BLOQUEADO" in w for w in hot_ram.warnings)


def test_sanity_checks_block_non_positive_batch_value():
    parser = DecisionParser()
    raw = json.dumps(
        {
            "actions": [
                {
                    "parameter": "batch_size",
                    "change": "set",
                    "value": 0,
                    "confidence": 0.9,
                    "reason": "invalid zero",
                }
            ],
            "strategy": "zero batch",
            "risk_level": "low",
            "expected_impact": "memory",
            "should_apply": True,
        }
    )
    decision = parser.parse(raw, current_state={"vram_percent": 60, "ram_percent": 50})
    assert decision.should_apply is False
    assert any("BLOQUEADO" in w for w in decision.warnings)


def test_parser_accepts_state_collector_payload(tmp_path):
    from pathlib import Path
    from monitor.state_collector import StateCollector

    cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    collector = StateCollector(config_path=str(cfg), collect_processes=False)
    try:
        collector.collect()
        state = collector.collect()
        payload = state.to_llm_payload()
    finally:
        collector.shutdown()

    parser = DecisionParser()
    raw = json.dumps(
        {
            "actions": [
                {
                    "parameter": "batch_size",
                    "change": "decrease",
                    "value": 1,
                    "confidence": 0.85,
                    "reason": "adjust to local state",
                }
            ],
            "strategy": "safe step",
            "risk_level": "low",
            "expected_impact": "stability",
            "should_apply": True,
        }
    )
    decision = parser.parse(raw, current_state=payload)
    assert decision.should_apply is True
    assert decision.actions[0].parameter == "batch_size"
