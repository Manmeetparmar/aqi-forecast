import json

from src.openaq_client import get

data = get("/locations/8118")
location = data["results"][0]

print("Station:", location["name"])
print("Locality:", location.get("locality"))
print("Coordinates:", location["coordinates"])
print()
print("Sensors:")
for sensor in location["sensors"]:
    parameter = sensor["parameter"]
    print(f"    sensor: {sensor["id"]} measures {parameter["name"]} in {parameter["units"]}")

with open("data/sample_location.json", "w") as f:
    json.dump(data, f, indent = 2)
