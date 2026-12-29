"""Settings: timers and limits from config.toml, secrets and contacts from .env."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import dotenv_values

from .detector import DetectorSettings
from .incident import Timers


class ConfigError(Exception):
    """A setting the user needs to fix. The message says how."""


@dataclass(frozen=True, slots=True)
class Contact:
    name: str
    chat_id: int
    primary: bool = False


@dataclass(frozen=True, slots=True)
class Settings:
    timers: Timers = field(default_factory=Timers)
    detector: DetectorSettings = field(default_factory=DetectorSettings)
    contacts: tuple[Contact, ...] = ()
    telegram_token: str | None = field(default=None, repr=False)
    camera: str | None = field(default=None, repr=False)  # the address may hold a password
    voice: bool = True


def load(config: Path | None = None, env: Path | None = Path(".env")) -> Settings:
    raw: dict = {}
    if config is not None:
        try:
            raw = tomllib.loads(config.read_text())
        except FileNotFoundError:
            raise ConfigError(f"Config file not found: {config}") from None
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{config} is not valid TOML: {e}") from None
    if unknown := set(raw) - {"voice", "timers", "detector"}:
        raise ConfigError(f"Unknown setting in {config}: {', '.join(sorted(unknown))}")
    voice = raw.get("voice", True)
    if not isinstance(voice, bool):
        raise ConfigError("voice must be true or false")
    secrets = {**(dotenv_values(env) if env and env.exists() else {}), **os.environ}
    return Settings(
        timers=_section(Timers, raw.get("timers", {}), "timers"),
        detector=_section(DetectorSettings, raw.get("detector", {}), "detector"),
        contacts=parse_contacts(secrets.get("ELDERGUARD_CONTACTS") or ""),
        telegram_token=(secrets.get("ELDERGUARD_TELEGRAM_TOKEN") or "").strip() or None,
        camera=(secrets.get("ELDERGUARD_CAMERA") or "").strip() or None,
        voice=voice,
    )


def _section(cls, values: dict, name: str):
    known = {f.name for f in fields(cls)}
    if unknown := set(values) - known:
        # A misspelt timer that silently keeps its default is worse than an error.
        raise ConfigError(f"Unknown setting in [{name}]: {', '.join(sorted(unknown))}")
    for key, value in values.items():
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value < 0:
            raise ConfigError(f"[{name}] {key} must be a number, zero or more")
    try:
        return cls(**values)
    except ValueError as e:
        raise ConfigError(f"[{name}] {e}") from None


def parse_contacts(text: str) -> tuple[Contact, ...]:
    """`Rina:12345, Tomas:67890`. The first person listed is the primary contact."""
    contacts = []
    for i, part in enumerate(p.strip() for p in text.split(",") if p.strip()):
        name, _, chat_id = part.rpartition(":")
        try:
            contacts.append(Contact(name.strip(), int(chat_id), primary=i == 0))
        except ValueError:
            name = ""
        if not name.strip():
            raise ConfigError("ELDERGUARD_CONTACTS must look like: Rina:12345, Tomas:67890")
    if len({c.name for c in contacts}) != len(contacts):
        raise ConfigError("ELDERGUARD_CONTACTS has the same name twice")
    return tuple(contacts)
