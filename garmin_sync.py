"""Sync .fit files from Garmin Connect into rides/ and runs/.

Downloads use Garmin's read-only Personal API. Its key is read from
GARMIN_PERSONAL_API_KEY or ~/.config/garmin/connect-personal-api-key; create one at
https://connect.garmin.com/app/settings/personalApiToken. login() keeps the unofficial
garminconnect client for writes such as workout uploads.
"""

import getpass
import io
import os
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator, resolve_api_key


TOKEN_DIR = os.path.expanduser("~/.garminconnect")


def login():
    """Unofficial garminconnect client: reuse cached tokens, else prompt for credentials and MFA.

    Credentials come from GARMIN_EMAIL/GARMIN_PASSWORD when set, otherwise they
    are prompted for. login() caches tokens under TOKEN_DIR, so this is only
    needed on the first run.
    """
    from garminconnect import Garmin

    email = os.environ.get("GARMIN_EMAIL")
    password = os.environ.get("GARMIN_PASSWORD")
    if not Path(TOKEN_DIR).exists():
        email = email or input("Garmin email: ")
        password = password or getpass.getpass("Garmin password: ")

    client = Garmin(email, password, prompt_mfa=lambda: input("MFA: "))
    client.login(TOKEN_DIR)
    return client


def personal_api_client() -> GarminPersonalApiClient:
    with PersonalApiAuthenticator() as auth:
        token = auth.obtain_token(resolve_api_key())
    return GarminPersonalApiClient(token.access_token)


def _activity_ids(
    client: GarminPersonalApiClient, activity_type: str, type_key: str | None, start_date: date | None
) -> list[str]:
    """IDs of matching activities, paging until a page brings nothing new.

    The search rejects subtypes such as virtual_ride (HTTP 400), so it filters on the
    parent type and type_key narrows the results here.
    """
    dates = {"start_date": start_date, "end_date": date.today()} if start_date else {}
    seen, ids = set(), []
    while True:
        page = client.search_activities(start=len(seen), limit=100, activity_type=activity_type, **dates)
        new = [a for a in page or [] if str(a["activityId"]) not in seen]
        if not new:
            return ids
        seen.update(str(a["activityId"]) for a in new)
        ids += [str(a["activityId"]) for a in new if type_key in (None, a["activityType"]["typeKey"])]


def _sync(
    out_dir: str, activity_type: str, type_key: str | None, days_back: int | None, sleep: float, label: str
) -> int:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    # Recursive so files moved into subfolders (e.g. rides/heat/) aren't fetched again.
    existing_ids = {p.name.split("_")[0] for p in out.rglob("*_ACTIVITY*.fit")}
    start_date = date.today() - timedelta(days=days_back) if days_back else None

    downloaded = 0
    with personal_api_client() as client:
        for aid in _activity_ids(client, activity_type, type_key, start_date):
            if aid in existing_ids:
                continue
            data = client.download_activity(aid)
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for name in zf.namelist():
                    if name.lower().endswith(".fit"):
                        target = out / f"{aid}_ACTIVITY.fit"
                        with zf.open(name) as src, open(target, "wb") as dst:
                            dst.write(src.read())
                        downloaded += 1
                        break
            time.sleep(sleep)

    print(f"Synced {downloaded} new {label}(s); {len(existing_ids)} already present.")
    return downloaded


def sync_rides(out_dir: str = "rides", days_back: int | None = None, sleep: float = 1.0) -> int:
    """All virtual rides by default; days_back limits it to recent ones."""
    return _sync(out_dir, "cycling", "virtual_ride", days_back, sleep, "ride")


def sync_runs(out_dir: str = "runs", days_back: int | None = 365, sleep: float = 1.0) -> int:
    return _sync(out_dir, "running", None, days_back, sleep, "run")


if __name__ == "__main__":
    sync_rides()
    sync_runs()
