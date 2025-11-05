# LLM-based CLI scheduling assistant
import datetime
import os.path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# 1) Read/Write scope
SCOPES = ["https://www.googleapis.com/auth/calendar"]

def main():
  creds = None
  if os.path.exists("token.json"):
    creds = Credentials.from_authorized_user_file("token.json", SCOPES)
  if not creds or not creds.valid:
    if creds and creds.expired and creds.refresh_token:
      creds.refresh(Request())
    else:
      flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
      creds = flow.run_local_server(port=0)
    with open("token.json", "w") as token:
      token.write(creds.to_json())

  try:
    service = build("calendar", "v3", credentials=creds)

    # 2) Create an event (America/New_York example)
    tz = "America/New_York"
    start = datetime.datetime(2025, 11, 6, 14, 0).astimezone()
    end   = datetime.datetime(2025, 11, 6, 15, 0).astimezone()

    event = {
      "summary": "Deep work block",
      "description": "Focus session",
      "start": {"dateTime": start.isoformat(), "timeZone": tz},
      "end":   {"dateTime": end.isoformat(),   "timeZone": tz},
      "reminders": {"useDefault": False, "overrides": [{"method": "popup", "minutes": 10}]},
      "recurrence": ["RRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR;COUNT=6"],
    }

    created = service.events().insert(calendarId="primary", body=event).execute()
    print("Created:", created["htmlLink"])

    # 3) Update it (optional)
    event_id = created["id"]
    event["summary"] = "Deep work (updated)"
    updated = service.events().patch(calendarId="primary", eventId=event_id, body=event).execute()
    print("Updated:", updated["htmlLink"])

  except HttpError as error:
    print(f"An error occurred: {error}")

if __name__ == "__main__":
  main()
