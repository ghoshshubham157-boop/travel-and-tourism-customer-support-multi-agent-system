



from functools import lru_cache
from pathlib import Path
import logging

from nemoguardrails import LLMRails, RailsConfig

logger = logging.getLogger(__name__)

GUARDRAILS_DIR = (
    Path(__file__).resolve().parents[2] / "guardrails"
)


@lru_cache(maxsize=1)
def rails():
    if not GUARDRAILS_DIR.exists():
        raise FileNotFoundError(
            f"Guardrails directory not found: {GUARDRAILS_DIR}"
        )

    config = RailsConfig.from_path(str(GUARDRAILS_DIR))

    # Verify the configured model
    for model in config.models:
        logger.info(
            "Guardrails model: engine=%s, model=%s, parameters=%s",
            model.engine,
            model.model,
            model.parameters
        )

    logger.info(
        "Initializing NeMo Guardrails from %s",
        GUARDRAILS_DIR
    )

    return LLMRails(config=config, verbose=True)


async def allowed(messages):
    try:
        result = await rails().check_async(messages=messages)

        status = getattr(result, "status", None)

        status = getattr(status, "value", status)

        logger.info("Guardrails check status: %s", status)

        return str(status).lower() == "passed"

    except Exception:
        logger.exception(
            "NeMo Guardrails LLM execution failed"
        )
        raise