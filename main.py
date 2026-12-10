import time
from enum import Enum

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

input_price = 0.75
cached_input = 0.075
output_price = 4.50

class Severity(Enum):
    UNKNOWN = "UNKNOWN"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentAnalysis(BaseModel):
    title: str
    severity: Severity
    affected_components: list[str]
    possible_causes: list[str]
    recommended_actions: list[str]
    requires_human_intervention: bool


def some_ml_program():
    from openai import OpenAI, APIError
    load_dotenv()
    client = OpenAI()

    incident_description = input("Write incident description\n")

    start_time = time.perf_counter()

    response = client.responses.parse(
        model="gpt-5.4-mini",
        input=incident_description,
        max_output_tokens=1000,
        text_format=IncidentAnalysis
    )

    finish_time = time.perf_counter()

    write_ml_recognition_info(start_time, finish_time, response)

    print(IncidentAnalysis.model_json_schema(), "\n")
    print(response.output_text, "\n")
    print(response.output_parsed, "\n")


def write_ml_recognition_info(start_time, finish_time, response):
    print(response.output_text)

    usage = response.usage

    cached_tokens = usage.input_tokens_details.cached_tokens
    uncached_tokens = usage.input_tokens - cached_tokens

    price = (
                    uncached_tokens * input_price
                    + cached_tokens * cached_input
                    + usage.output_tokens * output_price
            ) / 1_000_000

    print("\n\nnumber of input tokens: ")
    print(response.usage.input_tokens)

    print("\n\nnumber of output tokens: ")
    print(response.usage.output_tokens)

    print("\n\ntime: ")
    print(finish_time - start_time)

    print("\n\nprice: ")
    print(price)

    print("\n\ncashed price: ")
    print((cached_tokens * cached_input) / 1000000)


if __name__ == '__main__':
    some_ml_program()
