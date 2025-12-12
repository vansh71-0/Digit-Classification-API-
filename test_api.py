import requests

url = "http://127.0.0.1:5000/predict"

file_path = "C:/Users/vansh/Downloads/0kKxxK1YXSyWMEBtS.png"  # <-- put your test image here

with open(file_path, "rb") as f:
    files = {"file": ("test.png", f, "image/png")}
    response = requests.post(url, files=files)

print("Status Code:", response.status_code)
print("Raw Response:", response.text)

try:
    print("JSON:", response.json())
except Exception as e:
    print("JSON decode error:", e)
