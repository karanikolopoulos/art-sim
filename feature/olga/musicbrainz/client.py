import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from importlib.metadata import version

logger = logging.getLogger(__name__)

BASE_URL = "https://musicbrainz.org/ws/2/{entity}"
# required by the MusicBrainz API
USER_AGENT = f"art-sim/{version('feature')} ( https://github.com/karanikolopoulos/art-sim )"

# transient failures
RETRIABLE = frozenset({
    HTTPStatus.TOO_MANY_REQUESTS,
    HTTPStatus.INTERNAL_SERVER_ERROR,
    HTTPStatus.BAD_GATEWAY,
    HTTPStatus.SERVICE_UNAVAILABLE,
    HTTPStatus.GATEWAY_TIMEOUT,
})  # fmt: skip

# seconds: the server sheds load for a few seconds at a time, so many short waits beat a few long ones
MAX_BACKOFF = 10


class MusicBrainzUnavailable(Exception):
    """A request kept failing for a transient reason, so it says nothing about the entity."""


def is_retriable(error: urllib.error.URLError | TimeoutError) -> bool:
    return not isinstance(error, urllib.error.HTTPError) or error.code in RETRIABLE


class MusicBrainzClient:
    """Rate limited access to the MusicBrainz web service.

    Args:
        user_agent: Sent on every request. MusicBrainz rejects generic values.
        rate_limit: Minimum seconds between requests.
        retries: Attempts per request before giving up.
    """

    def __init__(self, user_agent: str = USER_AGENT, rate_limit: float = 1.0, retries: int = 10) -> None:
        self.user_agent = user_agent
        self.rate_limit = rate_limit
        self.retries = retries
        self._last_request = 0.0

    @property
    def headers(self) -> dict[str, str]:
        return {"User-Agent": self.user_agent, "Accept": "application/json"}

    def get(self, entity: str, **params: str | int) -> dict | None:
        """Request an endpoint, waiting out the rate limit and retrying transient failures.

        Args:
            entity: Path under the web service root (e.g. `artist/`).
            params: Query parameters, `fmt` is added.

        Returns:
            The decoded response, or None when MusicBrainz rejects the request, as for an unknown id.

        Raises:
            MusicBrainzUnavailable: Every attempt failed for a transient reason.
        """
        request = self._request(entity, params)

        for attempt in range(1, self.retries + 1):
            self._wait()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)
            except (urllib.error.URLError, TimeoutError) as error:
                if not is_retriable(error):
                    logger.debug("%s: %s", entity, error)
                    return None

                logger.warning("%s failed (attempt %d/%d): %s", entity, attempt, self.retries, error)
                if attempt < self.retries:
                    time.sleep(min(2**attempt, MAX_BACKOFF))

        raise MusicBrainzUnavailable(f"{entity} gave up after {self.retries} attempts")

    def _request(self, entity: str, params: dict[str, str | int]) -> urllib.request.Request:
        query = urllib.parse.urlencode({**params, "fmt": "json"})
        url = f"{BASE_URL.format(entity=entity)}?{query}"

        return urllib.request.Request(url, headers=self.headers)

    def _wait(self) -> None:
        """Hold off until `rate_limit` seconds have passed since the last request."""
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)

        self._last_request = time.monotonic()
