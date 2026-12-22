"""LLM layer: turns the model's numbers into an explanation and a retention email."""
import os
from openai import OpenAI

def retention_advice(customer, probability, effects, api_key):
    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    factors = "\n".join(f"- {name}={customer[name]}: {value:+.1%}" for name, value in effects[:4])
    prompt = f"""A churn model estimated this customer's risk of leaving at {probability:.0%}.
Customer: {customer}
Change in risk caused by each value, compared with a typical customer:
{factors}

Using only the facts above, write:
1. A short plain-English explanation of the risk (2-3 sentences).
2. Three retention actions.
3. A short, polite retention email. Do not mention the risk score, and do not invent discounts or prices."""
    reply = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content
