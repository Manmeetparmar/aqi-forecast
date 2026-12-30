import os

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.openaq.org/v3"

load_dotenv()

def get(path, params=None):
    headers={"X-API-Key": os.environ["OPENAQ_API_KEY"]}
    response = requests.get(BASE_URL + path, headers=headers, params=params, timeout=30,)
    response.raise_for_status()
    return response.json()
