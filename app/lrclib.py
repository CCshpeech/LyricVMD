"""Search LRCLIB's public catalogue without sending local audio or lyrics."""

import json
import math
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ENDPOINT = "https://lrclib.net/api/search"
TIMEOUT = 6
MAX_RESPONSE = 2 * 1024**2


class SearchError(Exception):
    def __init__(self, code, message, status, retry_after=0):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after


def parse_results(payload):
    if not isinstance(payload, list):
        raise ValueError("Expected an LRCLIB result list")
    results = []

    def field(record, key):
        value = record.get(key)
        return value.strip() if isinstance(value, str) else ""

    for record in payload[:20]:
        if not isinstance(record, dict) or record.get("instrumental") is True:
            continue
        title = field(record, "trackName") or field(record, "name")
        synced = field(record, "syncedLyrics")
        lyrics = synced or field(record, "plainLyrics")
        if not title or not lyrics:
            continue
        duration = record.get("duration")
        if type(duration) not in (int, float) or not 0 < duration <= 86400 or not math.isfinite(duration):
            duration = None
        results.append({"title": title, "artist": field(record, "artistName"),
                        "duration": duration, "synced": bool(synced), "lyrics": lyrics})
    return results


def search(title, artist=""):
    title, artist = title.strip(), artist.strip()
    if not title or max(len(title), len(artist)) > 150:
        raise SearchError("lyricsQuery", "Enter a song title of up to 150 characters.", 400)
    fields = {"track_name": title}
    if artist:
        fields["artist_name"] = artist
    request = Request(ENDPOINT + "?" + urlencode(fields),
                      headers={"Accept": "application/json", "User-Agent": "LyricVMD/1.0.0"})
    try:
        with urlopen(request, timeout=TIMEOUT) as response:
            data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise ValueError("Oversized LRCLIB response")
        return parse_results(json.loads(data))
    except HTTPError as exc:
        if exc.code in (429, 503):
            value = (exc.headers or {}).get("Retry-After", "")
            delay = int(value) if value.isascii() and value.isdecimal() and len(value) < 8 else 5
            raise SearchError("lyricsRetry", "LRCLIB is busy. Try again later.", exc.code, max(1, delay)) from exc
        raise SearchError("lyricsUnavailable", "LRCLIB search is temporarily unavailable.", 502) from exc
    except OSError as exc:
        raise SearchError("lyricsOffline", "Could not connect to LRCLIB.", 503) from exc
    except ValueError as exc:
        raise SearchError("lyricsUnavailable", "LRCLIB returned an unreadable response.", 502) from exc
