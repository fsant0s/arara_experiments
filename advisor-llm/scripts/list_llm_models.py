import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import LLM_PROVIDER_NAMES, configure_llm_provider
from llm_client import create_llm_client


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="List the models exposed by one configured LLM provider."
    )
    parser.add_argument(
        "--llm-provider",
        required=True,
        choices=LLM_PROVIDER_NAMES,
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_llm_provider(args.llm_provider)
    client = create_llm_client()
    for model_id in sorted(model.id for model in client.models.list()):
        print(model_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
