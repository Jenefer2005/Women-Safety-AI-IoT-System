
import serial
import csv
import time
import os

# ==================================
# ESP32 SERIAL CONNECTION
# ==================================

PORT = "COM5"       # CHANGE THIS to your actual ESP32 COM port
BAUD = 115200

# ==================================
# DATASET FILE
# ==================================

os.makedirs("dataset", exist_ok=True)

filename = os.path.join("dataset", "activity_data.csv")

# ==================================
# CONNECT TO ESP32
# ==================================

print("--------------------------------")
print(" WOMEN SAFETY AI DATA COLLECTION")
print("--------------------------------")

print("Connecting to ESP32...")

try:
    ser = serial.Serial(PORT, BAUD, timeout=2)

    time.sleep(2)

    print("ESP32 connected successfully!")

    # ==================================
    # SELECT ACTIVITY
    # ==================================

    print("\nSelect the activity:")
    print("1. Normal")
    print("2. Shaking")
    print("3. Fall (safe simulated movement)")

    choice = input("\nEnter choice (1/2/3): ").strip()

    activities = {
        "1": "normal",
        "2": "shaking",
        "3": "fall"
    }

    if choice not in activities:
        print("Invalid choice.")
        ser.close()
        raise SystemExit

    activity = activities[choice]

    print("\nSelected activity:", activity)

    # ==================================
    # OPEN CSV FILE
    # ==================================

    file_exists = os.path.exists(filename)

    with open(filename, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists or os.path.getsize(filename) == 0:

            writer.writerow([
                "gps_valid",
                "latitude",
                "longitude",
                "satellites",
                "acceleration",
                "battery",
                "alert",
                "activity"
            ])

        # ==================================
        # COLLECT SENSOR DATA
        # ==================================

        print("\nCollecting sensor data...")
        print("Keep the wearable in the selected activity.")
        print("Press CTRL + C to stop collection.\n")

        count = 0

        try:

            while True:

                line = ser.readline().decode(
                    "utf-8",
                    errors="ignore"
                ).strip()

                if line.startswith("DATA,"):

                    values = line.split(",")

                    if len(values) == 8:

                        writer.writerow(values + [activity])

                        file.flush()

                        count += 1

                        print(
                            "Reading:", count,
                            "| Acceleration:", values[5],
                            "| Activity:", activity
                        )

        except KeyboardInterrupt:

            print("\nData collection stopped.")

        print("\nTotal readings collected:", count)

    ser.close()

except serial.SerialException as error:

    print("\nERROR: Could not connect to ESP32.")
    print("Check the COM port and USB connection.")
    print("Details:", error)

print("\nProgram finished.")
