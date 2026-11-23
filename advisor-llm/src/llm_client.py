import os

from openai import DefaultHttpx2Client, OpenAI

from config import (
    LLM_MAX_RETRIES,
    LLM_REQUEST_TIMEOUT_SECONDS,
    llm_provider_base_url,
    llm_provider_configuration,
)


def create_llm_client():
    configuration = llm_provider_configuration()
    options = {
        "base_url": llm_provider_base_url(),
        "api_key": os.environ[configuration["api_key_env"]],
        "timeout": LLM_REQUEST_TIMEOUT_SECONDS,
        "max_retries": LLM_MAX_RETRIES,
    }
    if not configuration["verify"]:
        options["http_client"] = DefaultHttpx2Client(verify=False)
    return OpenAI(**options)
