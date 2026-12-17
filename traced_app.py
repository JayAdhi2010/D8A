import os
import langsmith
import time
from dotenv import load_dotenv

load_dotenv(override=True)

langsmith_api_key = (os.getenv("LANGSMITH_API_KEY") or os.environ.get("LANG_API_KEY") or "" ).strip("'\" \n\r\t")

openai_api_key = (os.getenv("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") or "" ).strip("'\" \n\r\t")

if not langsmith_api_key:
    raise ValueError("LANGSMITH_API_KEY is not set. Please set it in your environment variables or .env file.")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set. Please set it in your environment variables or .env file.")

os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
os.environ["OPENAI_API_KEY"] = openai_api_key
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "my-assignment-app"

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model="gpt-6-luna", api_key=openai_api_key, max_tokens=100)

prompt = ChatPromptTemplate.from_template("Give a concise 2-sentence explanation of {topic}.")

chain = prompt | model 

prompts = [
    "vector databases",
    "retrieval-augmented generation",
    "prompt engineering",
    "tokenization in LLMs",
]

total_input_tokens = 0
total_output_tokens = 0
total_tokens = 0
total_elapsed = 0.0

# 3. Iterate through each prompt and measure tokens + elapsed time
for idx, topic in enumerate(prompts, start=1):
  start = time.perf_counter()
  response = chain.invoke({"topic": topic})
  elapsed = time.perf_counter() - start
  total_elapsed += elapsed

  usage = getattr(response, "usage_metadata", None) or {}
  in_tok = usage.get("input_tokens", 0)
  out_tok = usage.get("output_tokens", 0)
  tot_tok = usage.get("total_tokens", in_tok + out_tok)

  total_input_tokens += in_tok
  total_output_tokens += out_tok
  total_tokens += tot_tok

  print(f"--- Run {idx}: {topic} ---")
  print(f"Answer: {response.content}")
  print(
      f"Tokens -> input: {in_tok}, output: {out_tok}, total: {tot_tok} | Time:"
      f" {elapsed:.2f}s\n"
  )

print("=== Summary Across All Runs ===")
print(f"Total Time: {total_elapsed:.2f}s")
print(
    f"Total Tokens -> input: {total_input_tokens}, output:"
    f" {total_output_tokens}, total: {total_tokens}"
)



