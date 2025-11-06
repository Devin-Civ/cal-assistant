# LLM-based CLI scheduling assistant
import datetime
import os
import json
import logging
from typing import Optional, Dict, Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Setup logging (file only, not terminal)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cal-assistant.log')
    ]
)
logger = logging.getLogger(__name__)

# Google Calendar API scope
SCOPES = ["https://www.googleapis.com/auth/calendar"]

# Initialize OpenAI client (will use OPENAI_API_KEY from .env file)
client = OpenAI()


def get_calendar_service():
    """Authenticate and return Google Calendar service."""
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
    
    return build("calendar", "v3", credentials=creds)


def get_calendar_list(service) -> list:
    """Fetch list of available calendars for the user."""
    try:
        calendar_list = service.calendarList().list().execute()
        calendars = []
        for calendar in calendar_list.get('items', []):
            calendars.append({
                'id': calendar['id'],
                'summary': calendar.get('summary', 'Unnamed'),
                'primary': calendar.get('primary', False)
            })
        logger.info(f"Fetched {len(calendars)} calendars: {[c['summary'] for c in calendars]}")
        return calendars
    except HttpError as error:
        logger.error(f"Error fetching calendar list: {error}")
        # Return at least primary calendar as fallback
        return [{'id': 'primary', 'summary': 'Primary', 'primary': True}]


def parse_event_with_llm(user_input: str, calendars: list = None, context: Optional[str] = None) -> Dict[str, Any]:
    """
    Use ChatGPT to parse user input and extract event details.
    Returns a dictionary with event information including suggested time.
    """
    current_time = datetime.datetime.now()
    current_date_str = current_time.strftime("%A, %B %d, %Y")
    current_time_str = current_time.strftime("%I:%M %p")
    
    system_prompt = f"""You are a helpful scheduling assistant. Parse the user's input and extract:
1. Event title/summary (keep BRIEF - e.g., "gym" not "gym workout", "lunch" not "lunch after gym")
2. Suggested date and time (be specific)
3. Duration in minutes (infer based on event type - see guidelines below)
4. Any additional context (put specific details in description field, not title)

Current date and time: {current_date_str} at {current_time_str}

IMPORTANT: Your goal is to make helpful suggestions and reduce the user's cognitive load. 
- If the user provides ANY time/date information (even vague like "morning", "afternoon", "early", "late", "tomorrow", "next week"), infer reasonable defaults and provide a suggestion. DO NOT ask for clarification.
- ONLY ask for clarification if there is COMPLETELY NO time or date information at all (e.g., user just says "gym" or "meeting" with no temporal context).

TITLE: Keep summaries brief and simple. Examples: "gym" (not "gym workout"), "lunch" (not "lunch after gym"), "run" (not "morning run"). Put specific details (like "leg workout" or "with Sarah") in the description field, not the title.

DURATION: Infer reasonable duration based on event type. Examples: gym (60 min), run (30 min), shower (10 min). If user specifies duration, use that.

CALENDAR SELECTION: Infer which calendar to use based on the event type. Available calendars: {json.dumps([{"name": c["summary"], "id": c["id"]} for c in (calendars or [])], indent=2) if calendars else "primary (default)"}
Match the event to the most appropriate calendar (e.g., "gym" or "workout" -> fitness calendar, "lunch" or "dinner" -> meals calendar). If no match, use "primary". If user explicitly specifies a calendar, use that. Use the calendar NAME (not id) in the display_text.

Respond ONLY with a JSON object in this exact format:
{{
    "summary": "Event title",
    "date": "YYYY-MM-DD",
    "time": "HH:MM",
    "duration_minutes": x,
    "description": "Calendar description field (goes to Google Calendar - put specific details here like \"leg workout\" or \"with Sarah\")",
    "calendar_id": "calendar_id_from_list_or_primary",
    "display_text": "User-facing display text formatted as: \"Event Title\" (Calendar Name) - date/time description. Example: \"Gym\" (Fitness) - tomorrow at 2 PM for 1 hour",
    "needs_clarification": false,
    "clarification_question": ""
}}

If needs_clarification is true, provide a helpful question in clarification_question (e.g., "When would you like to schedule this?"). Otherwise, set both to empty/false.

For relative times like "tonight", "tomorrow", "next week", calculate the actual date based on the current date.
For vague times like "early" (default to 9am), "late" (default to 10pm), "morning" (default to 9am), "afternoon" (default to 2pm), "evening" (default to 6pm), suggest reasonable defaults.
Always use 24-hour format for the time field (HH:MM).
The display_text should be a complete, natural sentence that describes the full event in a conversational way. Don't use punctuation."""

    user_prompt = user_input
    if context:
        user_prompt = f"Previous context: {context}\n\nUser input: {user_input}"
    
    logger.info(f"Parsing event - User input: '{user_input}'")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        # Ensure calendar_id is set (default to primary if not provided)
        if 'calendar_id' not in result or not result['calendar_id']:
            result['calendar_id'] = 'primary'
        logger.info(f"Parsed event - Summary: '{result.get('summary')}', Date: {result.get('date')}, Time: {result.get('time')}, Duration: {result.get('duration_minutes')} min, Calendar: '{result.get('calendar_id')}', Display: '{result.get('display_text')}', Calendar Description: '{result.get('description')}'")
        return result
    except Exception as e:
        logger.error(f"Error parsing event: {str(e)}")
        # Return error state instead of fake data
        return {
            "error": True,
            "error_message": f"Failed to parse event: {str(e)}",
            "summary": user_input,
            "calendar_id": "primary",
            "needs_clarification": True,
            "clarification_question": f"I encountered an error while processing your request: {str(e)}. Could you try rephrasing your event?"
        }


def refine_time_with_llm(user_feedback: str, previous_suggestion: Dict[str, Any], calendars: list = None) -> Dict[str, Any]:
    """
    Use ChatGPT to refine the time suggestion based on user feedback.
    """
    system_prompt = """You are a helpful scheduling assistant. The user gave feedback on an event suggestion.
Parse their feedback and update the time/date accordingly. If they say "later", "earlier", or give a specific time,
adjust the suggestion appropriately.

Respond ONLY with a JSON object in this exact format:
{
    "summary": "Event title",
    "date": "YYYY-MM-DD",
    "time": "HH:MM",
    "duration_minutes": x,
    "description": "Calendar description field (goes to Google Calendar - preserve from previous suggestion)",
    "calendar_id": "calendar_id_from_previous_suggestion",
    "display_text": "User-facing display text formatted as: \"Event Title\" (Calendar Name) - date/time description. Example: \"Gym\" (Fitness) - tomorrow at 2 PM for 1 hour",
    "needs_clarification": false,
    "clarification_question": ""
}

Always use 24-hour format for the time field (HH:MM).
Since we're refining an existing suggestion, needs_clarification should always be false.
Preserve the calendar_id from the previous suggestion unless the user explicitly requests a different calendar."""
    
    user_prompt = f"""Previous event data:
{json.dumps(previous_suggestion, indent=2)}

User feedback: {user_feedback}
Update the time/date (or any other specified details) based on this feedback and generate a new complete display_text."""
    
    logger.info(f"Refining event - Previous: {previous_suggestion.get('date')} {previous_suggestion.get('time')}, Feedback: '{user_feedback}'")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        # Preserve the summary and calendar_id from previous suggestion
        result["summary"] = previous_suggestion.get("summary", result.get("summary", "Event"))
        result["calendar_id"] = previous_suggestion.get("calendar_id", result.get("calendar_id", "primary"))
        logger.info(f"Refined event - Summary: '{result.get('summary')}', Date: {result.get('date')}, Time: {result.get('time')}, Duration: {result.get('duration_minutes')} min, Calendar: '{result.get('calendar_id')}', Display: '{result.get('display_text')}', Calendar Description: '{result.get('description')}'")
        return result
    except Exception as e:
        logger.error(f"Error refining event: {str(e)}")
        # Return previous suggestion with error flag
        result = previous_suggestion.copy()
        result["error"] = True
        result["error_message"] = f"Failed to refine time: {str(e)}"
        return result


def create_calendar_event(service, event_data: Dict[str, Any], timezone: str = "America/New_York") -> Dict[str, Any]:
    """
    Create a calendar event from parsed event data.
    """
    # Parse date and time
    date_str = event_data["date"]
    time_str = event_data["time"]
    duration = event_data.get("duration_minutes", 60)
    
    # Combine date and time - treat as being in the target timezone
    datetime_str = f"{date_str}T{time_str}:00"
    start_dt = datetime.datetime.strptime(datetime_str, "%Y-%m-%dT%H:%M:%S")
    # Mark the datetime as being in the target timezone (not UTC)
    start_dt = start_dt.replace(tzinfo=ZoneInfo(timezone))
    
    end_dt = start_dt + datetime.timedelta(minutes=duration)
    
    event = {
        "summary": event_data["summary"],
        "description": event_data.get("description", ""),
        "start": {
            "dateTime": start_dt.isoformat(),
            "timeZone": timezone
        },
        "end": {
            "dateTime": end_dt.isoformat(),
            "timeZone": timezone
        },
        "reminders": {
            "useDefault": False,
            "overrides": [{"method": "popup", "minutes": 10}]
        }
    }
    
    # Get calendar_id from event_data, default to primary
    calendar_id = event_data.get("calendar_id", "primary")
    
    try:
        logger.info(f"Creating calendar event - Calendar: '{calendar_id}', Event data: {json.dumps(event, indent=2)}")
        created = service.events().insert(calendarId=calendar_id, body=event).execute()
        logger.info(f"Event created successfully - ID: {created.get('id')}, Link: {created.get('htmlLink', 'N/A')}")
        return created
    except HttpError as error:
        logger.error(f"Error creating calendar event: {error}")
        raise Exception(f"An error occurred: {error}")


def format_event_description(event_data: Dict[str, Any], calendars: list = None) -> str:
    """Get the user-facing display text."""
    # Handle error states
    if event_data.get("error", False):
        error_msg = event_data.get("error_message", "Error processing event")
        return f"[Error: {error_msg}]"
    
    # GPT generates the display text in the correct format, just return it
    return event_data.get("display_text", event_data.get("summary", "Event"))


def main():
    """Main conversational loop."""
    print("\n>> Welcome to Cal, your personal scheduling assistant.")
    print(">> Respond \"good\" to accept an event, \"quit\" to exit the program.\n")
    
    # Initialize calendar service
    try:
        service = get_calendar_service()
    except Exception as e:
        print(f"Error authenticating with Google Calendar: {e}")
        return
    
    # Fetch available calendars once at startup
    calendars = get_calendar_list(service)
    
    while True:
        print(">> Please enter an event you'd like to schedule:\n")
        user_input = input("> ").strip().lower()
        
        if user_input == "quit":
            print("\n>> Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Parse initial event
        print("\n>> Working on it!\n")
        event_data = parse_event_with_llm(user_input, calendars=calendars)
        
        # Check for error state
        if event_data.get("error", False):
            error_msg = event_data.get("error_message", "An error occurred")
            print(f">> {error_msg}\n")
            print(">> Please try again or type 'quit' to exit.\n")
            continue
        
        # Check if clarification is needed
        if event_data.get("needs_clarification", False):
            clarification = event_data.get("clarification_question", "When would you like to schedule this?")
            print(f">> {clarification}\n")
            clarification_input = input("> ").strip()
            logger.info(f"Clarification requested - Question: '{clarification}', User response: '{clarification_input}'")
            
            if not clarification_input or clarification_input.lower() == "quit":
                if clarification_input.lower() == "quit":
                    print("\n>> Goodbye!")
                    return
                continue
            
            # Re-parse with the clarification
            combined_input = f"{user_input} {clarification_input}"
            event_data = parse_event_with_llm(combined_input, calendars=calendars)
            
            # Check for error state after re-parsing
            if event_data.get("error", False):
                error_msg = event_data.get("error_message", "An error occurred")
                print(f">> {error_msg}\n")
                print(">> Please try again or type 'quit' to exit.\n")
                continue
        
        event_description = format_event_description(event_data, calendars=calendars)
        
        # Refinement loop
        while True:
            print(f">> How does {event_description} sound?\n")
            feedback = input("> ").strip().lower()
            
            if feedback == "good":
                # Confirm and create event
                logger.info(f"User accepted event - Final data: {json.dumps({k: v for k, v in event_data.items() if k not in ['error', 'error_message']}, indent=2)}")
                final_description = format_event_description(event_data, calendars=calendars)
                print(f"\n>> Okay, I'll schedule {final_description}.\n")
                
                try:
                    print(">> Updating your calendar ...\n")
                    created_event = create_calendar_event(service, event_data)
                    print(">> Done!\n")
                    print(f">> Calendar entry sent to Google API - succeeded.\n")
                    print(f">> Event link: {created_event.get('htmlLink', 'N/A')}\n")
                except Exception as e:
                    logger.error(f"Error in main loop creating event: {e}")
                    print(f">> Error: {e}\n")
                
                # Ask about recurrence
                print(">> Would you like to make it a recurring event? Or schedule something else?\n")
                break
            
            elif feedback == "quit":
                print("\n>> The event will not be scheduled. Goodbye!")
                return
            
            else:
                # Refine based on feedback
                print("\n>> Working on it!\n")
                event_data = refine_time_with_llm(feedback, event_data, calendars=calendars)
                
                # Check for error state
                if event_data.get("error", False):
                    error_msg = event_data.get("error_message", "An error occurred while refining the time")
                    print(f">> {error_msg}\n")
                    print(">> Using the previous suggestion. Please try again.\n")
                    # Continue with previous suggestion (error flag will be ignored)
                
                event_description = format_event_description(event_data, calendars=calendars)


if __name__ == "__main__":
    main()
