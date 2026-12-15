from anthropic import Anthropic
from pydantic import BaseModel, Field, ValidationError

class Item(BaseModel):
    name: str
    qty: int = Field(gt=0)

class ItemList(BaseModel):
    items: list[Item] = Field(min_length=1)

def main() -> None:
    client = Anthropic()
    prompt = "Extract items from: 2 apples and 3 bananas."

    for _ in range(3):
        resp = client.messages.parse(
            model="claude-haiku-5-5",
            max_tokens=256,
            output_format=ItemList,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.parsed_output:
            print(resp.parsed_output.model_dump())
            break
        try:
            Item.model_validate_json(resp.content[0].text)
        except ValidationError as e:
            prompt = f"{prompt}\nFix this validation error: {e}"


if __name__ == "__main__":
    main()
