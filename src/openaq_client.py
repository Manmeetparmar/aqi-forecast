import os

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.openaq.org/v3"

load_dotenv()
API_KEY = os.environ["OPENAQ_API_KEY"]

def get(path, params=None):
    response = requests.get(BASE_URL + path, headers={"X-API-Key": API_KEY}, params=params, timeout=30,)
    response.raise_for_status()
    return response.json()
