"""Demo: analyse one claim.

    python demo.py
    python demo.py --image "data/raw/images/data3a/validation/03-severe/<file>.JPEG" \
                   --description "My car was badly crushed in a head-on collision."
"""
import argparse
import json

from src.pipeline import Claim, analyze_claim

SAMPLE_TABULAR = {
    "Month": "Dec", "WeekOfMonth": 2, "DayOfWeek": "Monday", "Make": "Honda",
    "AccidentArea": "Urban", "DayOfWeekClaimed": "Tuesday", "MonthClaimed": "Dec",
    "WeekOfMonthClaimed": 2, "Sex": "Female", "MaritalStatus": "Single", "Age": 30,
    "Fault": "Policy Holder", "PolicyType": "Sedan - Collision", "VehicleCategory": "Sport",
    "VehiclePrice": "20000 to 29000", "RepNumber": 5, "Deductible": 400, "DriverRating": 1,
    "Days_Policy_Accident": "more than 30", "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "none", "AgeOfVehicle": "7 years", "AgeOfPolicyHolder": "26 to 30",
    "PoliceReportFiled": "No", "WitnessPresent": "No", "AgentType": "External",
    "NumberOfSuppliments": "none", "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle", "Year": 1995, "BasePolicy": "Collision",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="path to a photo of the damaged car")
    parser.add_argument("--description", default="The rear bumper has a small dent after a parking accident.")
    args = parser.parse_args()

    claim = Claim("DEMO-001", args.description, args.image, SAMPLE_TABULAR)
    result = analyze_claim(claim)

    print(f"\nDECISION: {result['decision']}")
    for title, items in (("Flags", result["flags"]), ("Notes", result["notes"])):
        if items:
            print(f"{title}:")
            for item in items:
                print("  -", item)
    print("\nEvidence:")
    for name, ev in result["evidence"].items():
        detail = ev.get("explanation", ["-"])[0] if ev.get("explanation") else "-"
        print(f"  {name:8s} [{ev['status']}] {detail}")
    print("\nFull JSON:\n" + json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
