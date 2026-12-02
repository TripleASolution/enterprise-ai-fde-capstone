import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Define strict enterprise schema
class LeadIntakeRecord(BaseModel):
    company_name: str = Field(description="Legal or operating name of the prospect company.")
    contact_name: str = Field(description="Primary decision maker full name.")
    pain_points: list[str] = Field(description="Specific operational or technical bottlenecks mentioned.")
    urgency_tier: str = Field(description="Classify strictly as 'High', 'Medium', or 'Low'.")
    estimated_deal_value_usd: float | None = Field(default=None, description="Estimated annual contract value if mentioned.")

# 2. Define a mock enterprise tool for function calling
def lookup_crm_account_status(company_name: str) -> str:
    """Checks whether a company already exists in the enterprise CRM.

    Args:
        company_name: The name of the company to look up.
    """
    mock_db = {
        "ascex": "Existing Active Client - Tier 1 SLA",
        "hailed": "Partner Account - Active Pipeline",
    }
    key = company_name.lower().strip()
    for k, status in mock_db.items():
        if k in key:
            return status
    return "Net-New Prospect - No existing CRM record"

def extract_structured_lead(raw_transcript: str) -> LeadIntakeRecord:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Extract structured lead intelligence from this intake note:\n\n{raw_transcript}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LeadIntakeRecord,
            temperature=0.1,
        ),
    )
    return LeadIntakeRecord.model_validate_json(response.text)

def enrich_with_crm_tool(company_name: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Check the CRM status for {company_name} and summarize next steps.",
        config=types.GenerateContentConfig(
            tools=[lookup_crm_account_status],
            temperature=0.2,
        ),
    )
    return response.text

if __name__ == "__main__":
    sample_note = (
        "Spoke with Kevin at ASCEX LLC today. Their main bottleneck is manual site security "
        "dispatch logs across their Sparks laydown yard—takes 12 hours a week to reconcile. "
        "They want an automated system live before next quarter. Budget is around $48,000/yr."
    )
    record = extract_structured_lead(sample_note)
    print("Structured Extraction:\n", record.model_dump_json(indent=2))
    print("\nCRM Tool Check:\n", enrich_with_crm_tool(record.company_name))
