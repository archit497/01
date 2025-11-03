import boto3
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

aws_client = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.getenv("AWS_DEFAULT_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

def get_embedding(text: str):
    response = aws_client.invoke_model(
        modelId=os.getenv("EMBEDDING_MODEL_ID"),
        contentType="application/json",
        body=f'{{"inputText": "{text}"}}'
    )
    result = response['body'].read().decode('utf-8')
    import json
    vec = json.loads(result)["embedding"]
    return np.array(vec)
