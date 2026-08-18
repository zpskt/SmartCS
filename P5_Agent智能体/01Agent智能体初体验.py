from langchain.agents import create_agent
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.tools import tool




if __name__ == '__main__':
    @tool(description="查询天气")
    def get_weather() -> str:
        return "晴天"

    @tool(description="查询新闻")
    def get_news() -> str:
        return "今日新闻:315美宜佳便利店卖假烟"

    agent = create_agent(
        model=ChatTongyi(model="qwen3-max"),  # 智能体的大脑LLM
        tools=[get_weather,get_news],  # 向智能体提供工具列表
        system_prompt="你是一个聊天助手，可以回答用户问题。",
    )

    res = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "今天有什么新闻？"},
            ]
        }
    )

    for msg in res["messages"]:
        print(type(msg).__name__, msg.content)
