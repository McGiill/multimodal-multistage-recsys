"""텍스트 검색 Query Understanding: 가격 규칙, 사전 규칙(동의어·blockers·부정 표현), 규칙 우선 LLM 채우기 (실제 모델 없이)."""

import json

import pytest

from src.common.config import load_config
from src.search.query_filters import (
    LLMExtractor, QueryFilters, QueryUnderstanding, parse_price, parse_rules, split_negation,
)

CFG = load_config("query_filters")
DICTIONARY = load_config(CFG["dictionary"])


@pytest.mark.parametrize(
    "text, lo, hi, rest",
    [
        ("black knit under $50", None, 50, "black knit"),
        ("jeans less than 40 dollars", None, 40, "jeans"),
        ("white shirt over $25", 25, None, "white shirt"),
        ("grey hoodie $20-$35", 20, 35, "grey hoodie"),
        ("dress between $20 and $40", 20, 40, "dress"),
        ("coat 30 to 60 dollars", 30, 60, "coat"),
        ("boots $80 or less", None, 80, "boots"),
        ("bag at least $15 and under $30", 15, 30, "bag"),
        ("$50 jeans", None, None, "$50 jeans"),           # 조건 없는 금액은 필터 아님
        ("size 8 to 10 shoes", None, None, "size 8 to 10 shoes"),  # $ / dollars 없는 범위는 가격 아님
        ("t-shirt under 9.99", None, 9.99, "t-shirt"),
    ],
)
def test_parse_price(text, lo, hi, rest) -> None:
    assert parse_price(text, CFG["price"]) == (lo, hi, rest)


def test_rules_fallback() -> None:
    f = parse_rules("men's striped navy shirt", DICTIONARY, CFG)
    assert f.kinds == ["shirt"] and f.colors == ["navy"] and f.patterns == ["stripe"] and f.audience == "men"
    assert parse_rules("dress for women", DICTIONARY, CFG).audience == "women"  # "women" 안의 "men"으로 잡히지 않음
    assert not parse_rules("something warm", DICTIONARY, CFG)


def _understanding(outputs: dict[str, str]) -> QueryUnderstanding:
    """generate가 정해진 문자열을 돌려주는 LLM (모델 로딩 없음)."""
    qu = QueryUnderstanding(CFG, DICTIONARY)
    qu.llm._load = lambda: True
    qu.llm.generate = lambda query: outputs[query]
    return qu


def _answer(**fields) -> str:
    empty = {"kind": [], "color": [], "pattern": [], "audience": None, "price_min": None, "price_max": None}
    return json.dumps(empty | fields)


def test_llm_fills_only_empty_fields_and_price_comes_from_rules() -> None:
    qu = _understanding({
        "men's festival jeans less than $40": _answer(kind=["shorts"], color=["navy"], audience="women",
                                                      price_min=40, price_max=40),
    })
    f = qu.parse("men's festival jeans less than $40")
    assert f.source == "rules+llm" and f.colors == ["navy"]          # 규칙이 비워 둔 칸만 LLM 값
    assert f.kinds == ["pants"] and f.audience == "men"             # 규칙이 찾은 칸은 그대로
    assert (f.price_min, f.price_max) == (None, 40)  # LLM의 min=40(방향 오류) 대신 규칙 값
    assert f.text == "men's festival jeans"


def test_llm_only_when_rules_leave_words() -> None:
    calls = []
    qu = _understanding({})
    qu.llm.generate = lambda query: calls.append(query) or _answer(kind=["coat"])
    f = qu.parse("women's black leather boots over $60")  # leather는 ignore_words → 규칙이 전부 설명
    assert calls == [] and f.source == "rules" and f.kinds == ["shoes"]
    assert qu.parse("festival boots").source == "rules+llm" and calls == ["festival boots"]


def test_llm_cannot_add_negated_or_blocked_values() -> None:
    qu = _understanding({
        "festival dress but not black": _answer(kind=["dress"], color=["black"]),
        "black tie event dress": _answer(kind=["dress", "tie"], color=["black"]),
    })
    assert qu.parse("festival dress but not black").colors == []
    f = qu.parse("black tie event dress")
    assert f.kinds == ["dress"] and f.colors == []


def test_llm_price_only_when_number_in_query() -> None:
    qu = _understanding({
        "warm winter coat": _answer(kind=["coat"], price_max=100),       # 검색어에 없는 가격 → 버림
        "festival coat around 60 bucks": _answer(kind=["coat"], price_max=60),  # 규칙이 못 찾은 가격 → 숫자가 있으면 사용
    })
    assert qu.parse("warm winter coat").price_max is None
    assert qu.parse("festival coat around 60 bucks").price_max == 60


def test_llm_failure_falls_back_to_rules() -> None:
    qu = _understanding({"black festival boots": '{"kind": ["shoes"], "col'})  # 시간 초과로 덜 끝난 JSON
    f = qu.parse("black festival boots")
    assert f.source == "rules" and f.kinds == ["shoes"] and f.colors == ["black"]

    qu.llm._load = lambda: False  # 모델 로딩 실패
    assert qu.parse("red festival dress").source == "rules"


def test_llm_validate_drops_unknown_values() -> None:
    llm = LLMExtractor(CFG["llm"], kinds=["knit"], colors=["black"], patterns=["stripe"], audiences=["women"])
    out = llm.validate({"kind": ["knit", "spaceship", "knit"], "color": ["charcoal grey"], "pattern": [],
                        "audience": "aliens", "price_min": 0, "price_max": "50", "visual_description": " thick wool "})
    assert out == {"kind": ["knit"], "color": [], "pattern": [], "audience": None, "price_min": None, "price_max": None,
                   "visual_description": "thick wool"}


def test_llm_lists_capped_at_max_array_length() -> None:
    kinds = ["shirt", "tee", "knit", "hoodie", "cardigan"]
    llm = LLMExtractor(CFG["llm"] | {"max_array_length": 3}, kinds=kinds, colors=[], patterns=[], audiences=[])
    assert llm.schema()["properties"]["kind"]["maxItems"] == 3  # 생성 단계에서 제한
    assert llm.validate({"kind": kinds})["kind"] == ["shirt", "tee", "knit"]  # 그래도 넘치면 검증에서 자름


def test_llm_prompt_and_schema() -> None:
    few_shot = CFG["llm"] | {"few_shot": True, "describe": {"enabled": False}}  # 기본 모델용 형식
    llm = LLMExtractor(few_shot, kinds=["knit"], colors=["black"], patterns=["stripe"], audiences=["women"])
    schema = llm.schema()
    assert schema["properties"]["kind"]["items"]["enum"] == ["knit"]
    assert "visual_description" not in schema["properties"]
    messages = llm.messages("q")
    assert messages[-1] == {"role": "user", "content": "q"}
    assert len(messages) == 2 + 2 * len(CFG["llm"]["examples"])
    assert json.loads(messages[2]["content"])["price_max"] == 50  # 빈 칸은 [] / null로 채운 예시 답


def test_llm_lora_format() -> None:
    """LoRA 모델 형식: 예시 없음, 상황 풀이 지시 + 칸 (마지막 칸)."""
    lora = CFG["llm"] | {"few_shot": False, "describe": CFG["llm"]["describe"] | {"enabled": True}}
    llm = LLMExtractor(lora, kinds=["knit"], colors=["black"], patterns=["stripe"], audiences=["women"])
    messages = llm.messages("q")
    assert len(messages) == 2 and CFG["llm"]["describe"]["prompt"] in messages[0]["content"]
    assert list(llm.schema()["properties"])[-1] == "visual_description"


def test_use_llm_false_uses_rules_only() -> None:
    calls = []
    qu = _understanding({})
    qu.llm.generate = lambda query: calls.append(query) or _answer(kind=["coat"])
    f = qu.parse("black festival boots under $40", use_llm=False)
    assert calls == [] and f.source == "rules" and f.kinds == ["shoes"] and f.price_max == 40
    assert qu.parse("black festival boots under $40").source == "rules+llm"


def test_cache_skips_generation() -> None:
    calls = []
    qu = _understanding({})
    qu.llm.generate = lambda query: calls.append(query) or _answer(kind=["coat"])
    qu.parse("festival coat")
    qu.parse("festival coat")
    assert calls == ["festival coat"]


def test_catalog_values() -> None:
    qu = QueryUnderstanding(CFG | {"llm": {"enabled": False}}, DICTIONARY)
    values = qu.catalog_values(QueryFilters(kinds=["knit"], colors=["black"], patterns=["stripe"], audience="kids"))
    assert values == {"category_l3": DICTIONARY["kinds"]["knit"]["l3"], "color": ["Black"], "pattern": ["Stripe"],
                      "category_l1": ["Baby/Children"]}
    assert qu.catalog_values(QueryFilters()) == {"category_l3": None, "color": None, "pattern": None, "category_l1": None}


def _rules(text: str) -> QueryFilters:
    return QueryUnderstanding(CFG | {"llm": {"enabled": False}}, DICTIONARY).parse(text)


def test_synonyms() -> None:
    f = _rules("white trainers")
    assert f.kinds == ["shoes"] and f.colors == ["white"]
    assert _rules("grey jumper").kinds == ["knit"]
    assert _rules("navy blue dress").colors == ["navy"]                # 긴 표현 우선 (blue 따로 안 잡힘)
    f = _rules("baby blue cardigan")
    assert f.colors == ["sky"] and f.audience is None                  # 색 이름 속 baby는 고객층 아님
    assert _rules("shirt dress").kinds == ["dress"]
    assert "trainers" not in str(DICTIONARY["targets"])                # 원본 사전(스타일 사진 검색용)은 그대로


def test_blockers() -> None:
    assert _rules("bikini top").kinds == []
    f = _rules("black tie event dress")
    assert f.kinds == ["dress"] and f.colors == []
    assert _rules("pajama pants").kinds == []
    assert _rules("black tie event dress").text == "black tie event dress"  # CLIP 문장에는 남음


@pytest.mark.parametrize(
    "text, positive_has, negated",
    [
        ("dress but not black", "dress", "black"),
        ("not red, a green scarf", "green scarf", "red"),
        ("black or navy coat, not brown", "black or navy coat", "brown"),
        ("anything but a dress", "", "a dress"),
        ("jeans not skinny, blue", "blue", "skinny"),
        ("non-striped shirt", "shirt", "striped"),
        ("no-show socks", "no-show socks", ""),                        # 붙은 no-는 부정 아님
    ],
)
def test_split_negation(text, positive_has, negated) -> None:
    positive, only_negated = split_negation(text, CFG["negation"])
    assert positive_has in " ".join(positive.split()) and only_negated == negated


def test_negation_rules() -> None:
    assert _rules("dress but not black").colors == []
    assert _rules("pants other than jeans").kinds == ["pants"]
    assert _rules("non-striped shirt").patterns == []
    assert _rules("cardigan but not for kids").audience is None
    f = _rules("cardigan no more than $45")                           # 가격 표현의 no는 부정으로 보지 않음
    assert f.kinds == ["cardigan"] and f.price_max == 45
