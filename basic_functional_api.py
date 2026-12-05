"""@entrypoint と @task の最小サンプル。

LLM 呼び出しを @task に切り出し、@entrypoint から呼び出すワークフロー。
StateGraph を使わず、関数定義だけでワークフローを記述できる。
"""

import litellm
from langchain_litellm import ChatLiteLLM
from langgraph.func import entrypoint, task

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")


@task
def summarize(text: str) -> str:
    """与えられたテキストを 80 字程度で要約する。"""
    response = llm.invoke(
        [
            {"role": "system", "content": "与えられた文章を80字程度の日本語で要約してください。前置きは不要です。"},
            {"role": "user", "content": text},
        ]
    )
    return str(response.content)


@entrypoint()
def summarize_workflow(text: str) -> dict:
    """要約タスクを呼び出し、結果を辞書で返すエントリーポイント。"""
    summary_future = summarize(text)
    summary = summary_future.result()
    return {"original_length": len(text), "summary": summary}


if __name__ == "__main__":
    sample_text = (
        "LiteLLMはOpenAI互換のインターフェースで100以上のLLMプロバイダーを統一的に呼び出せるPythonライブラリです。"
        "OpenAI・Anthropic・Gemini・Bedrock・Vertex AI・Ollamaなどをモデル名の文字列を変えるだけで切り替えられ、"
        "プロバイダー固有のSDKやAPIフォーマットの差異を吸収します。"
        "ストリーミング・非同期呼び出し・フォールバック・コスト追跡といった本番運用で必要な機能も標準で備えており、"
        "アプリケーションロジックとモデル選定を疎結合に保ちながら開発を進められます。"
    )

    result = summarize_workflow.invoke(sample_text)
    print("=== 要約ワークフローの実行結果 ===")
    print(f"原文の長さ: {result['original_length']}文字")
    print(f"要約: {result['summary']}")
