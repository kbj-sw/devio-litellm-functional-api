"""StateGraph と Functional API の書き比べサンプル。

商品検索 → 在庫確認 という同一フローを Functional API で書き直し、
StateGraph 版（litellm-langgraph/custom_graph_agent.py）と比較する。
"""

import litellm
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.func import entrypoint, task
from langgraph.prebuilt import ToolNode

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")


@tool
def search_product(query: str) -> str:
    """商品を検索します。"""
    products = {
        "ノートPC": "商品A: 15.6インチ、メモリ16GB、SSD 512GB — ¥120,000",
        "キーボード": "商品B: メカニカル、日本語配列、Cherry MX赤軸 — ¥15,000",
        "モニター": "商品C: 27インチ、4K、IPS液晶 — ¥45,000",
    }
    for key, value in products.items():
        if key in query:
            return value
    return f"'{query}'に一致する商品は見つかりませんでした"


@tool
def check_stock(product_name: str) -> str:
    """商品の在庫状況を確認します。商品IDまたはカテゴリ名（例: 商品A、ノートPC）を受け付けます。"""
    stock = {
        "商品A": "在庫あり（残り3台）",
        "商品B": "在庫あり（残り12個）",
        "商品C": "在庫なし（入荷予定: 1週間後）",
        "ノートPC": "在庫あり（残り3台）",
        "キーボード": "在庫あり（残り12個）",
        "モニター": "在庫なし（入荷予定: 1週間後）",
    }
    for key, value in stock.items():
        if key in product_name:
            return value
    return "在庫情報が見つかりません"


tools = [search_product, check_stock]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)

SYSTEM_PROMPT = (
    "あなたは商品検索アシスタントです。"
    "ユーザーの質問に対して、必ずツールを使って情報を取得してから回答してください。"
    "推測で回答せず、ツールの結果に基づいて回答してください。"
)


@task
def call_model(messages: list) -> AIMessage:
    """LLM を呼び出して AIMessage を返す。"""
    response = llm_with_tools.invoke(messages)
    return response


@task
def call_tools(message: AIMessage) -> list:
    """tool_calls を実行して ToolMessage のリストを返す。"""
    result = tool_node.invoke({"messages": [message]})
    return result["messages"]


@entrypoint()
def product_agent(user_query: str) -> dict:
    """ReAct ループを Functional API で記述する。

    StateGraph で書く場合は add_node / add_conditional_edges でループを定義するが、
    Functional API では普通の while ループで書ける。
    """
    messages: list = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_query),
    ]

    max_steps = 5
    for step in range(max_steps):
        ai_message = call_model(messages).result()
        messages.append(ai_message)
        if not ai_message.tool_calls:
            return {"messages": messages, "final_answer": ai_message.content}
        if step == max_steps - 1:
            raise RuntimeError(f"ReAct ループが上限 {max_steps} ステップに達しました。最終回答が得られていません。")
        tool_messages = call_tools(ai_message).result()
        messages.extend(tool_messages)

    raise RuntimeError("unreachable")


if __name__ == "__main__":
    result = product_agent.invoke("ノートPCを探しています。在庫はありますか？")
    print("=== Functional API 版エージェントの実行結果 ===")
    for msg in result["messages"]:
        role = msg.type
        content = getattr(msg, "content", "")
        if content:
            print(f"\n[{role}] {content}")

    print("\n=== 最終回答 ===")
    print(result["final_answer"])
