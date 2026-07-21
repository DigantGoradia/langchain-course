from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# Tools (LangChain @tool decorator)


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""

    print(f">> Executing get_product_price with product: {product}")
    prices = {
        "laptop": 1999.99,
        "headphones": 199.99,
        "keyboard": 49.99,
        "mouse": 29.99,
    }

    return prices.get(product.lower(), -1.0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return final price."""

    print(
        f">> Executing apply_discount with price: {price}, discount_tier: {discount_tier}"
    )

    if price < 0:
        return -1.0

    discount_percentages = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
        "platinum": 20,
    }

    discount_percentage = discount_percentages.get(discount_tier.lower(), 0)
    print(f">>>Discount percentage for tier '{discount_tier}': {discount_percentage}%")
    discounted_price = price * (1 - discount_percentage / 100)
    print(f">>>Discounted price: {discounted_price}")

    return round(discounted_price, 2)


# Agent loop


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("*" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant."
                "You have access to a product catalog tool "
                "and discount tool. \n\n"
                "STRICT RULES - you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price of the product.\n"
                "2. Only call apply_discount after you have obtained the product price from get_product_price.\n"
                "Pass the exact price returned from get_product_price to apply_discount - DO NOT pass a made-up price.\n"
                "3. NEVER calculate the discount yourself. "
                "You MUST call apply_discount tool to get the final price after discount.\n"
                "4. If the user doesn't specify discounrt tier, "
                "ask them which tier to use - DO NOT assume a default tier.\n"
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n -- Iteration {iteration} --")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # if there are no tool calls, we are done
        if not tool_calls:
            print("No tool calls detected. Final answer:")
            print(ai_message.content)
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Tool call detected: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)

        if not tool_to_use:
            print(f"Error: Tool '{tool_name}' not found.")
            raise ValueError(f"Tool '{tool_name}' not found.")

        observation = tool_to_use.invoke(tool_args)
        print(f"Tool '{tool_name}' returned: {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(
                content=str(observation), tool_name=tool_name, tool_call_id=tool_call_id
            )
        )


if __name__ == "__main__":
    print("Welcome to the LangChain Agent Loop with Tool Calling!")
    print()
    result = run_agent("What is the price of a keyboard with a silver tier discount?")
