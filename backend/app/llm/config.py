"""LLM configuration loaded from environment variables."""

import os


class LLMConfig:
    """Configuration for the LLM layer.

    Reads all settings from environment variables with sensible defaults
    for the GLM (ZhipuAI) OpenAI-compatible API.
    """

    GLM_API_KEY: str
    GLM_BASE_URL: str
    GLM_MODEL_ORCHESTRATOR: str
    GLM_MODEL_WORKER: str
    GLM_MODEL_REVIEWER: str
    GLM_MODEL_WRITER: str

    def __init__(self) -> None:
        self.GLM_API_KEY = os.environ.get("GLM_API_KEY", "")
        self.GLM_BASE_URL = os.environ.get(
            "GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
        )
        self.GLM_MODEL_ORCHESTRATOR = os.environ.get(
            "GLM_MODEL_ORCHESTRATOR", "glm-4-plus"
        )
        self.GLM_MODEL_WORKER = os.environ.get("GLM_MODEL_WORKER", "glm-4-flash")
        self.GLM_MODEL_REVIEWER = os.environ.get("GLM_MODEL_REVIEWER", "glm-4-plus")
        self.GLM_MODEL_WRITER = os.environ.get("GLM_MODEL_WRITER", "glm-4-plus")


settings = LLMConfig()
