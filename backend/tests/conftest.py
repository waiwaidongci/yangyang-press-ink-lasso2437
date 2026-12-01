import os
import sys
from pathlib import Path

import pytest

# Lifespan validation requires a secret; tests never verify real JWTs.
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-0123456789")
os.environ.setdefault("MEMORY_REGISTRY", "true")

# Make ``src`` importable when pytest runs from the repository root or backend/.
BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.domain.registry_memory import InMemoryStripRegistry  # noqa: E402
from src.services.shared_ink import SharedInkService  # noqa: E402


@pytest.fixture
def registry() -> InMemoryStripRegistry:
    return InMemoryStripRegistry()


@pytest.fixture
def service(registry) -> SharedInkService:
    return SharedInkService(registry)
