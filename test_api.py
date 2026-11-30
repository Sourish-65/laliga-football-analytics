import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("FOOTBALL_DATA_API_KEY")

url = "https://api.football-data.org/v4/competitions/PD"

headers = {
    "X-Auth-Token": API_KEY
}

response = requests.get(url, headers=headers)

if response.status_code == 200:
    print("API connected successfully!")
    print("Competition:", response.json()["name"])
else:
    print("API Error:", response.status_code)
    print(response.text)