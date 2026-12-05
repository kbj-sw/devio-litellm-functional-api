"""@entrypoint(checkpointer=...) と interrupt() を組み合わせた HITL サンプル。

エッセイを生成 → 人間レビューを interrupt で待つ → 再開して結果を返す
というワークフローを Functional API で書く。

previous パラメータを使うと、同じ thread_id での前回返り値を参照できる。
"""

import litellm
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import Command, interrupt

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")


@task
def compose_essay(topic: str) -> str:
    """与えられたトピックで 3 文程度のミニエッセイを生成する。"""
    response = llm.invoke(
        [
            {"role": "system", "content": "与えられたトピックで3文程度の短いエッセイを日本語で書いてください。"},
            {"role": "user", "content": topic},
        ]
    )
    return str(response.content)


@entrypoint(checkpointer=InMemorySaver())
def review_workflow(topic: str, *, previous: dict | None = None) -> dict:
    """エッセイ生成 → 人間レビュー → 結果返却のワークフロー。

    @task でラップしたエッセイ生成は checkpoint にキャッシュされるため、
    interrupt から resume された際に再生成は走らない。

    previous には同じ thread_id で前回 invoke が返した値が入る。
    """
    essay = compose_essay(topic).result()
    review = interrupt({"question": "このエッセイを承認しますか？", "essay": essay})
    return {
        "topic": topic,
        "essay": essay,
        "review": review,
        "previous_review": previous.get("review") if previous else None,
    }


def run_once(topic: str, thread_id: str, mock_review: str) -> dict:
    """1セッション = 初回呼び出し + interrupt + resume を1回ぶん実行する。"""
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n--- thread_id={thread_id} / topic={topic!r} ---")
    first = review_workflow.invoke(topic, config)
    interrupt_payload = first["__interrupt__"][0].value
    print("[中断] 人間に判断を仰ぎます")
    print(f"  question: {interrupt_payload['question']}")
    print(f"  essay: {interrupt_payload['essay']}")
    print(f"  (擬似レビュー: {mock_review!r})")

    resumed = review_workflow.invoke(Command(resume=mock_review), config)
    print("[再開] ワークフロー完了")
    print(f"  review: {resumed['review']}")
    print(f"  previous_review: {resumed['previous_review']}")
    return resumed


if __name__ == "__main__":
    # 1回目: previous は None
    run_once("LiteLLM の魅力", thread_id="thread-A", mock_review="approved")

    # 2回目: 同じ thread_id で別トピックを実行 → previous に1回目の結果が入る
    run_once("LangGraph の魅力", thread_id="thread-A", mock_review="needs revision")
