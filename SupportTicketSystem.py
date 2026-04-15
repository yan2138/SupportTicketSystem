import os
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

async def llm_call(prompt):
    response = await client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

async def step1_clean(text):
    return await llm_call(f"Fix typos and standardize this message: {text}")

async def step2_classify(text):
    return await llm_call(f"Classify this message into ONLY one category: Technical Issue / Billing Issue / Complaint / Inquiry. Message: {text}")

async def step3_generate_reply(text, category):
    return await llm_call(f"Customer message: {text}, Category: {category}. Generate a customer service reply draft.")

async def route_handler(category, cleaned):
    if "Technical" in category:
        return await llm_call(f"Technical Issue: {cleaned}. Provide troubleshooting steps.")
    elif "Billing" in category:
        return await llm_call(f"Billing Issue: {cleaned}. Provide refund/bill explanation.")
    elif "Complaint" in category:
        return await llm_call(f"Complaint: {cleaned}. Generate an empathetic and soothing reply.")
    else:
        return await llm_call(f"Inquiry: {cleaned}. Provide a clear answer.")

async def analyze_sentiment(text):
    return await llm_call(f"Analyze sentiment: Positive / Neutral / Negative. Only output the result. Text: {text}")

async def extract_key_info(text):
    return await llm_call(f"Extract product, issue, time from this text, output concisely: {text}")

async def reflection_cycle(reply):
    evaluate = await llm_call(f"Evaluate this customer service reply: tone, accuracy, completeness, give score and issues: {reply}")
    improved = await llm_call(f"Optimize the reply based on the evaluation: {evaluate}\nOriginal reply: {reply}")
    return improved

async def main():
    user_input = "My purchased software won't open, it crashes immediately when I run it, I want a refund!"
    print("User Input:", user_input)

    cleaned = await step1_clean(user_input)
    category = await step2_classify(cleaned)
    draft = await step3_generate_reply(cleaned, category)
    print("\n=== Prompt Chaining Result ===")
    print("Cleaned:", cleaned)
    print("Category:", category)
    print("Draft Reply:", draft)

    routed_reply = await route_handler(category, cleaned)
    print("\n=== Routing Result ===")
    print("Routed Reply:", routed_reply)

    sentiment, info = await asyncio.gather(analyze_sentiment(cleaned), extract_key_info(cleaned))
    print("\n=== Parallel Processing Result ===")
    print("Sentiment:", sentiment)
    print("Key Info:", info)

    final = await reflection_cycle(routed_reply)
    print("\n=== Reflection & Optimization Result ===")
    print("Final Optimized Reply:", final)

if __name__ == "__main__":
    asyncio.run(main())