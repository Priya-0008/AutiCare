
import requests

BASE_URL = "http://127.0.0.1:5000"

# Enter your login token after logging in
token = input("Paste your login access token: ").strip()

headers = {
    "Authorization": f"Bearer {token}"
}

# Create a screening profile
response = requests.post(
    f"{BASE_URL}/api/profiles",
    headers=headers,
    json={
        "name": "Test Profile",
        "date_of_birth": "2018-05-15"
    }
)

print("\nCREATE PROFILE:")
print("Status:", response.status_code)
print("Response:", response.json())

# Get all screening profiles
response = requests.get(
    f"{BASE_URL}/api/profiles",
    headers=headers
)

print("\nGET ALL PROFILES:")
print("Status:", response.status_code)
print("Response:", response.json())
