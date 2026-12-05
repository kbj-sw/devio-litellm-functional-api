"""@task を future として並列実行するサンプル。

複数の @task を呼び出すと future が返り、result() を呼び出すまで実行が並走する。
3都市の天気コメントを LLM に並列で生成させ、最後にまとめる。
"""

import time

import litellm
from langchain_litellm import ChatLiteLLM
from langgraph.func import entrypoint, task

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")

WEATHER_DATA = {
    "東京": "晴れ、気温25°C、湿度60%",
    "大阪": "曇り、気温23°C、湿度70%",
    "札幌": "雪、気温-2°C、湿度80%",
}


@task
def comment_on_weather(city: str) -> str:
    """都市名を受け取り、天気データを踏まえた一言コメントを LLM に生成させる。"""
    weather = WEATHER_DATA[city]
    response = llm.invoke(
        [
            {"role": "system", "content": "天気データを踏まえて、その都市を訪れる人向けの一言アドバイスを40字以内で書いてください。前置きは不要です。"},
            {"role": "user", "content": f"{city}の天気: {weather}"},
        ]
    )
    return str(response.content).strip()


@entrypoint()
def parallel_weather_comments(cities: list[str]) -> dict:
    """複数都市のコメント生成を並列起動して集約する。"""
    started_at = time.time()
    futures = [comment_on_weather(city) for city in cities]
    comments = {city: f.result() for city, f in zip(cities, futures, strict=True)}
    elapsed = time.time() - started_at
    return {"comments": comments, "elapsed_sec": round(elapsed, 2)}


if __name__ == "__main__":
    cities = ["東京", "大阪", "札幌"]
    result = parallel_weather_comments.invoke(cities)
    print("=== 並列コメント生成 ===")
    for city, comment in result["comments"].items():
        print(f"[{city}] {comment}")
    print(f"\n所要時間: {result['elapsed_sec']}秒（{len(cities)}都市の LLM 呼び出しを並列実行）")
