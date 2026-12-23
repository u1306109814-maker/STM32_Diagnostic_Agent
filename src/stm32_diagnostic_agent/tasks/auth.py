"""JWT authentication and offline test token minting for multi-user task API."""

import argparse
from dataclasses import dataclass
import math
import os
import sys
import time
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt import InvalidTokenError

ALLOWED_ALGORITHMS = ("HS256",)
MIN_SECRET_BYTES = 32
_INSECURE_SECRETS = frozenset({
    "secret", "changeme", "default", "insecure", "jwt-secret", "stm32-secret",
    "0" * 32, "a" * 32, "test", "password",
})


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Immutable verified identity derived solely from a validated JWT."""

    user_id: str
    expires_at: float


@dataclass(frozen=True, slots=True)
class JWTSettings:
    """Validated HS256 JWT verification settings shared across workers."""

    secret: str
    issuer: str
    audience: str

    def __post_init__(self) -> None:
        if not isinstance(self.secret, str) or len(self.secret.encode("utf-8")) < MIN_SECRET_BYTES:
            raise ValueError(f"JWT secret must be at least {MIN_SECRET_BYTES} bytes")
        if self.secret.strip().lower() in _INSECURE_SECRETS:
            raise ValueError("JWT secret must not use a known insecure placeholder")
        if not isinstance(self.issuer, str) or not self.issuer.strip():
            raise ValueError("JWT issuer must be nonempty")
        if not isinstance(self.audience, str) or not self.audience.strip():
            raise ValueError("JWT audience must be nonempty")

    @classmethod
    def from_env(cls) -> "JWTSettings":
        return cls(
            secret=os.environ["STM32_TASK_JWT_SECRET"],
            issuer=os.environ["STM32_TASK_JWT_ISSUER"],
            audience=os.environ["STM32_TASK_JWT_AUDIENCE"],
        )


def decode_jwt(token: str, settings: JWTSettings, *, now: float | None = None) -> AuthenticatedUser:
    """Verify HS256 signature and required claims; ignore client-asserted roles."""
    if not isinstance(token, str) or not token.strip():
        raise InvalidTokenError("empty token")
    try:
        header = jwt.get_unverified_header(token)
    except InvalidTokenError as exc:
        raise InvalidTokenError("malformed header") from exc
    if header.get("alg") not in ALLOWED_ALGORITHMS:
        raise InvalidTokenError("disallowed algorithm")

    options = {
        "require": ["exp", "iss", "aud", "sub"],
        "verify_signature": True,
        "verify_exp": True,
        "verify_iss": True,
        "verify_aud": True,
    }
    payload = jwt.decode(
        token,
        settings.secret,
        algorithms=list(ALLOWED_ALGORITHMS),
        issuer=settings.issuer,
        audience=settings.audience,
        options=options,
        leeway=0,
    )
    sub = payload.get("sub")
    exp = payload.get("exp")
    if not isinstance(sub, str) or not sub.strip() or sub != sub.strip() or "\x00" in sub or len(sub) > 128:
        raise InvalidTokenError("invalid subject")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(exp):
        raise InvalidTokenError("invalid expiration")
    current_time = time.time() if now is None else now
    if float(exp) <= current_time:
        raise InvalidTokenError("token expired")
    return AuthenticatedUser(user_id=sub.strip(), expires_at=float(exp))


def issue_jwt(
    user_id: str,
    settings: JWTSettings,
    *,
    ttl_seconds: int = 3600,
    now: float | None = None,
    extra_claims: dict | None = None,
) -> str:
    """Offline/controlled helper to mint HS256 JWTs for pre-configured test users."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be nonempty")
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive")
    issued = int(time.time() if now is None else now)
    payload: dict = {
        "sub": user_id.strip(),
        "iss": settings.issuer,
        "aud": settings.audience,
        "iat": issued,
        "exp": issued + int(ttl_seconds),
    }
    if extra_claims:
        for key, value in extra_claims.items():
            if key not in payload:
                payload[key] = value
    return jwt.encode(payload, settings.secret, algorithm="HS256")


def build_jwt_dependency(settings: JWTSettings):
    """Return a FastAPI dependency yielding an AuthenticatedUser from Bearer JWT."""
    bearer = HTTPBearer(auto_error=False)

    def authenticate(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> AuthenticatedUser:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(401, "unauthorized")
        try:
            return decode_jwt(credentials.credentials, settings)
        except (InvalidTokenError, ValueError, TypeError, OverflowError):
            raise HTTPException(401, "unauthorized") from None

    return authenticate


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mint a controlled test JWT for STM32 Task API.")
    parser.add_argument("--user-id", required=True, help="Pre-configured database user id (sub).")
    parser.add_argument("--ttl", type=int, default=3600, help="Token lifetime in seconds (default: 3600).")
    args = parser.parse_args(argv)
    settings = JWTSettings.from_env()
    print(issue_jwt(args.user_id, settings, ttl_seconds=args.ttl))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
