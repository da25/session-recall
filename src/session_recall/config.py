"""Central configuration (pydantic-settings) with layered precedence.

Precedence (high → low):  env (`SESSION_RECALL_*`) · `.env` · `$SESSION_RECALL_HOME/
config.toml` (default `~/.session-recall/config.toml`) · code defaults.  CLI flags (Typer)
override per-invocation on top.

Portability: everything the tool owns lives under one home dir, `~/.session-recall/`
(config.toml + index.db), relocatable via `SESSION_RECALL_HOME`. No per-user paths are
baked in. (On the data-dir choice vs platformdirs/XDG, see docs/RESEARCH-AND-DECISIONS §23.)

Tiers:
- operational    — ollama/model/paths/batch: vary by environment; env + TOML + CLI.
- quality knobs  — rrf_k, pool, pin_bonus, max_embed_chars: env/TOML overridable so the
                   golden-eval can sweep them; intentionally NOT on the main CLI surface.
- locked (code)  — the task prefixes and the fingerprint composition: changing them would
                   silently corrupt the model contract or the embed-cache, so they are not
                   configuration.

Anything that changes the embedded TEXT self-invalidates via each chunk's content_hash;
anything that changes the VECTOR for the same text lives in `model_fingerprint`. So no knob
here can silently poison the index.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

APP_HOME = Path(os.environ.get("SESSION_RECALL_HOME", Path.home() / ".session-recall")).expanduser()
CONFIG_TOML = APP_HOME / "config.toml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SESSION_RECALL_", env_file=".env", extra="ignore")

    # --- operational ---
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "embeddinggemma-2:270m"
    embed_dim: int = 768
    prompt_version: str = "v1"  # part of the fingerprint; bump → re-embed
    embed_batch_size: int = 32
    embed_timeout: float = 120.0
    projects_dir: Path = Path.home() / ".claude" / "projects"
    db_path: Path = APP_HOME / "index.db"

    # --- subagents (§29/§6): ON by default (eval-proven: no regression + new recall).
    # Subagent transcripts (…/subagents/agent-*.jsonl) are attributed to their PARENT session
    # (via each record's sessionId) and de-ranked, so they add recall without flooding the
    # pool as separate sessions. Set false to exclude them.
    include_subagents: bool = True
    sidechain_weight: float = 0.85  # multiplicative de-rank on a subagent chunk's fused score

    # --- quality knobs (env/TOML; swept by the eval, not on the main CLI) ---
    max_embed_chars: int = 4096  # ~1,024 tok; EmbeddingGemma local-attention window
    rrf_k: int = 60
    pool: int = 30  # per-lane candidate depth before fusion
    pin_bonus: float = 1.0  # exact-identifier pin weight (dominates one lane's RRF)
    fuzzy_weight: float = 0.3  # de-rank for the opt-in fuzzy (trigram-overlap) lane (§30/typo)

    def model_fingerprint(self) -> str:
        """Embed-cache identity; a change here invalidates cached vectors (re-embed)."""
        return f"{self.embed_model}|d{self.embed_dim}|{self.prompt_version}"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=CONFIG_TOML),
            file_secret_settings,
        )


settings = Settings()
