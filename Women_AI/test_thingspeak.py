
import requests

CHANNEL_ID = "3597019"
READ_API_KEY = "PASTE_YOUR_READ_API_KEY_HERE"

url = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json"

params = {
    "api_key": READ_API_KEY.strip(),
    "results": 5
}

try:
    response = requests.get(url, params=params, timeout=20)

    print("HTTP Status:", response.status_code)
    print("ThingSpeak Response:", response.text[:1000])

    if response.status_code == 200:
        data = response.json()
        print("Connection successful!")
        print("Number of readings:", len(data.get("feeds", [])))
    else:
        print("Connection unsuccessful.")

except requests.exceptions.RequestException as error:
    print("Network error:", error)
