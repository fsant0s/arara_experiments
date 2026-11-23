import json


def print_trace(sender, recipient, message):
    print(f"{sender} -> {recipient}")
    if isinstance(message, str):
        print(message)
    else:
        print(json.dumps(message, ensure_ascii=False, indent=2))
