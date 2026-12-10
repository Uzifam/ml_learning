import time
from dotenv import load_dotenv

def some_ml_program():
    from openai import OpenAI

    input_price = 0.75
    cached_input = 0.075
    output_price = 4.50

    load_dotenv()
    client = OpenAI()

    prompt = input("Input prompt for Chat GPT model\n")

    start_time = time.perf_counter()

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        instructions="You are professional school teacher",
        max_output_tokens=1000
    )

    finish_time = time.perf_counter()

    print(response.output_text)

    print("\n\nnumber of input tokens: ")
    print(response.usage.input_tokens)

    print("\n\nnumber of output tokens: ")
    print(response.usage.output_tokens)

    print("\n\ntime: ")
    print(finish_time - start_time)

    print("\n\nprice: ")
    print((response.usage.input_tokens * input_price + response.usage.output_tokens * output_price) / 1000000)

    print("\n\ncashed price: ")
    print((response.usage.input_tokens_details.cached_tokens * cached_input) / 1000000)

    print("\n\n\n\n")

    prompt_second = input("Input prompt for Chat GPT model\n")

    response_other = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt_second,
        previous_response_id=response.id,
        max_output_tokens=1000
    )

    print("\n\nprice: ")
    print((response.usage.input_tokens * input_price + response.usage.output_tokens * output_price) / 1000000)

    print("\n\ncashed price: ")
    print((response.usage.input_tokens_details.cached_tokens * cached_input) / 1000000)

    print(response_other.output_text)

if __name__ == '__main__':
    some_ml_program()
