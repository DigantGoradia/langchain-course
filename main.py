"""
Langchain
"""

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    
    information = """
Warren Edward Buffett (/ˈbʌfɪt/ BUFF-it; born August 30, 1930)[2] is an American investor and philanthropist who is the chairman and former CEO of the conglomerate Berkshire Hathaway. As a result of his success, Buffett is one of the best-known investors in the world. According to Forbes, as of January 2026, Buffett's estimated net worth stood at US$148.9 billion, making him the ninth-richest person in the world.[3]

Buffett was born in Omaha, Nebraska. The son of U.S. congressman and businessman Howard Buffett, he developed an interest in business and investing during his youth. He entered the Wharton School of the University of Pennsylvania in 1947 before graduating from the University of Nebraska in Lincoln at 20. He went on to graduate from Columbia Business School, where he molded his investment approach around the concept of value investing pioneered by Benjamin Graham. He attended New York Institute of Finance to focus on his economics background and soon pursued a business career.

He then began several business ventures and investment partnerships, including one with Graham. He created Buffett Partnership Ltd. in 1956 and his investment firm eventually acquired textile manufacturer Berkshire Hathaway, applying its name to a diversified holding company. Buffett emerged as the company's chairman and majority shareholder in 1970. In 1978, fellow investor and long-time business associate Charlie Munger joined Buffett as vice-chairman.[4][5]

From 1970 to 2026, Buffett presided as the chairman and largest shareholder of Berkshire Hathaway, one of America's foremost holding companies and world's leading corporate conglomerates. He has been referred to as the "Oracle" or "Sage" of Omaha by global media as a result of having accumulated a massive fortune derived from his business and investment success.[6][7] Buffett adheres to the principles of value investing and frugality despite his wealth.[8] Buffett met Chuck Feeney and has pledged to give away 99 percent[9] of his fortune to philanthropic causes, primarily via the Gates Foundation. He founded The Giving Pledge in 2010, with Bill Gates and Melinda French Gates, whereby billionaires pledge to give away at least half of their fortunes.[10][11] In 2026, as a result of Bill Gates' ties to Jeffrey Epstein, he would server ties to the Gates Foundation,which he was estimated to have donated $48 billion since 2006, instead redirecting money he intended to give to the foundation in the future to four foundations run by his family.[12][13] At Berkshire Hathaway's investor conference on May 3, 2025, Buffett requested that the board appoint Greg Abel to succeed him as the company's chief executive officer by the year's end while he remained chairman.[14]

    """

    summary_template = """
    Given the information {info} about the person, I want to create:
    1. A short summary
    2. Two interesting facts about the person
    """

    summary_prompt = PromptTemplate(
        input_variables=["info"],
        template=summary_template,
    )

    # llm = GoogleGenerativeAI(model="gemini-flash-latest", temperature=0.7)
    llm = ChatOllama(model="gpt-oss", temperature=0.7)
    chain = summary_prompt | llm
    response = chain.invoke(input={"info": information})
    print(response.content)

if __name__ == "__main__":
    main()
