"""The LoRA experiment's training data must stay apart from what the evaluation measures."""

import json
from pathlib import Path

from beyondme.evaluation import model_bench
from beyondme.evaluation.rag_eval import DEMO, load_questions
from beyondme.llm import Message
from experiments.lora.make_dataset import Call, is_valid, to_example, tools_ok
from experiments.lora.make_questions import QUESTIONS

LORA = Path(__file__).resolve().parents[1] / "experiments" / "lora"


def test_saved_questions_match_the_generator():
    saved = json.loads((LORA / "train_questions.json").read_text(encoding="utf-8"))
    assert saved["questions"] == QUESTIONS


def test_training_questions_are_not_evaluation_questions():
    evaluation = {q["question"].strip().lower() for q in load_questions()}
    evaluation |= {q.get("previous", "").strip().lower() for q in load_questions()} - {""}
    evaluation |= {q["prompt"].strip().lower() for q in model_bench.load_questions()["questions"]}
    for question in QUESTIONS:
        assert question["question"].strip().lower() not in evaluation, question["id"]
        assert question.get("previous", "").strip().lower() not in evaluation, question["id"]


def test_training_documents_are_separate_and_exist():
    docs = {p.name for p in (LORA / "train_docs").glob("*.md")}
    demo = {p.stem for p in DEMO.rglob("*") if p.is_file()}
    assert docs and not {Path(d).stem for d in docs} & demo
    for question in QUESTIONS:
        assert set(question["sources"]) <= docs, question["id"]
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)


def test_some_questions_are_kept_back_for_validation():
    held = [q["id"] for q in QUESTIONS if is_valid(q["id"])]
    assert 5 <= len(held) <= len(QUESTIONS) // 4


def test_a_tool_round_becomes_a_chat_example():
    tool = {"type": "function", "function": {"name": "calculate", "parameters": {}}}
    call = Call(
        messages=[Message("system", "rules"), Message("user", "2+2?"),
                  Message("assistant", "", tool_calls=({"function": {"name": "calculate",
                                                                     "arguments": '{"expression": "2+2"}'}},)),
                  Message("tool", '{"result": "4"}', tool_name="calculate")],
        tools=[tool], content="4", tool_calls=[])
    example = to_example(call)
    roles = [m["role"] for m in example["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    # The Gemma 4 template refuses arguments given as a JSON string.
    assert example["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"expression": "2+2"}
    assert example["messages"][3]["name"] == "calculate"
    assert example["messages"][-1] == {"role": "assistant", "content": "4"}
    assert example["tools"] == [tool]


def test_required_tools():
    assert tools_ok({"tools": ["spending"]}, ["spending"]) == (True, "")
    assert tools_ok({"tools": ["days_between|deadlines"]}, ["deadlines"])[0]
    assert not tools_ok({"tools": ["calculate"]}, [])[0]
    assert tools_ok({}, [])[0]
