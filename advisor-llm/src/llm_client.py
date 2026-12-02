import os

import agents  # ARARA resolves its client module only after its agents package.
from capabilities.clients.openai import OpenAIClient
from openai import DefaultHttpx2Client

from config import (
    LLM_MAX_RETRIES,
    LLM_REQUEST_TIMEOUT_SECONDS,
    llm_provider_base_url,
    llm_provider_configuration,
)


def create_llm_client():
    configuration = llm_provider_configuration()
    client = OpenAIClient(
        base_url=llm_provider_base_url(),
        api_key=os.environ[configuration["api_key_env"]],
        max_retries=LLM_MAX_RETRIES,
    ).client
    options = {"timeout": LLM_REQUEST_TIMEOUT_SECONDS}
    if not configuration["verify"]:
        options["http_client"] = DefaultHttpx2Client(verify=False)
    return client.with_options(**options)
