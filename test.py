from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()


client = OpenAI(
  api_key= os.getenv("NVIDIA_NIM"),
  base_url="https://integrate.api.nvidia.com/v1"
)

response = client.embeddings.create(
    input=["What is the capital of France?"],
    model="nvidia/nv-embed-v1",
    encoding_format="float",
    extra_body={"input_type": "query", "truncate": "NONE"}
)

print(response.data[0].embedding)
