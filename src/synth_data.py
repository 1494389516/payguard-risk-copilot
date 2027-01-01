"""Synthetic transactions. No pattern IDs or generator state reach the model."""

import numpy as np
import pandas as pd

DAY = 86400


def generate(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    users, n = 9000, 77000
    email = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com"]
    device = ["iOS Device", "Android/SM-G991", "Windows", "MacOS"]
    profile = pd.DataFrame({
        "card1": np.arange(users) + 1000,
        "card2": rng.integers(100, 601, users),
        "card3": rng.choice([150, 185], users, p=[.92, .08]),
        "card4": rng.choice(["visa", "mastercard", "discover", "american express"],
                            users, p=[.54, .34, .07, .05]),
        "card5": rng.integers(100, 237, users),
        "card6": rng.choice(["debit", "credit"], users, p=[.62, .38]),
        "addr1": np.arange(users) // 20 + 100,
        "addr2": rng.choice([87, 60], users, p=[.95, .05]),
        "P_emaildomain": rng.choice(email, users),
        "DeviceInfo": rng.choice(device, users),
    })
    typical = rng.lognormal(4, .65, users)
    risk = rng.random(users) < .06
    ids = rng.integers(users, size=n)
    seconds = rng.integers(90 * DAY, size=n)
    amount = typical[ids] * rng.lognormal(0, .55, n)
    labels = rng.random(n) < (.003 + .034 * risk[ids])
    rows = list(zip(ids, seconds, amount, labels, [None] * n, [False] * n))

    # Ordinary repeat purchases and retries make velocity alone ambiguous.
    for i in rng.choice(np.flatnonzero(seconds < 89 * DAY), 300, replace=False):
        rows.append((ids[i], seconds[i] + rng.integers(5, 1200), amount[i], False, None, False))

    for _ in range(115):
        u, start = rng.integers(users), rng.integers(90 * DAY - 3600)
        count = rng.integers(5, 13)
        for j, dt in enumerate(sorted(rng.choice(3600, count, replace=False))):
            rows.append((u, start + dt, typical[u] * (.12 + .24 * j), True, None, False))

    # Sample cards from the same address group so the composite device key is shared.
    for _ in range(110):
        start, group = rng.integers(89 * DAY), rng.integers(users // 20)
        shared = rng.choice(device)
        for u in group * 20 + rng.choice(20, rng.integers(4, 9), replace=False):
            rows.append((u, start + rng.integers(DAY), typical[u] * rng.uniform(.5, 2),
                         True, shared, False))

    # Anchor each takeover to a real purchase; use the observed prior week as scale.
    used = {row[0] for row in rows[n:]}
    takeover_end = len(rows) + 390
    for i in rng.permutation(np.flatnonzero((seconds > 7 * DAY) & (seconds < 89 * DAY))):
        if ids[i] in used:
            continue
        u, t = ids[i], seconds[i] + rng.integers(3600, DAY)
        prior = amount[(ids == u) & (seconds < t) & (seconds >= t - 7 * DAY)]
        new_device = rng.choice([d for d in device if d != profile.at[u, "DeviceInfo"]])
        rows.append((u, t, prior.mean() * rng.uniform(5, 15), True, new_device, False))
        used.add(u)
        if len(rows) == takeover_end:
            break

    for day in (82, 83):
        for group in rng.choice(users // 20, 15, replace=False):
            cards = profile.index[(profile.addr1 == group + 100) & (profile.card4 == "visa")]
            if not len(cards):
                continue
            for j, u in enumerate(rng.choice(cards, 12)):
                rows.append((u, day * DAY + 36000 + j * 90 + rng.integers(60),
                             rng.uniform(8, 155), True, "CloudPhone_Emulator_v2", True))

    # Hard negatives: bulk buyers mimic velocity bursts, shared devices mimic card rings.
    for _ in range(115):
        u, start = rng.integers(users), rng.integers(90 * DAY - 3600)
        for dt in rng.choice(3600, rng.integers(3, 11), replace=False):
            rows.append((u, start + dt, typical[u] * rng.lognormal(0, .55), False, None, False))
    for _ in range(110):
        start, group = rng.integers(89 * DAY), rng.integers(users // 20)
        shared = rng.choice(device)
        for u in group * 20 + rng.choice(20, rng.integers(4, 9), replace=False):
            rows.append((u, start + rng.integers(DAY), typical[u] * rng.lognormal(0, .55),
                         False, shared, False))

    uid, dt, amt, fraud, override, incident = map(np.asarray, zip(*rows))
    frame = profile.iloc[uid].reset_index(drop=True)
    size = len(frame)
    frame["TransactionID"] = rng.permutation(size) + 2987000
    frame["TransactionDT"] = dt
    frame["TransactionAmt"] = np.round(amt, 2)
    frame["isFraud"] = fraud.astype(int)
    frame["ProductCD"] = np.where(incident, "C", rng.choice(
        list("WHCSR"), size, p=[.55, .1, .17, .08, .1]))
    frame["R_emaildomain"] = rng.choice([*email, None], size)
    frame["C1"] = rng.poisson(4, size)
    frame["C2"] = rng.poisson(2, size)
    frame["D1"] = rng.integers(0, 365, size)
    frame["DeviceInfo"] = np.where(pd.isna(override), frame.DeviceInfo, override)
    frame["DeviceType"] = np.where(frame.DeviceInfo.isin(["Windows", "MacOS"]), "desktop", "mobile")
    return (frame.drop(columns=["DeviceType", "DeviceInfo"]),
            frame[["TransactionID", "DeviceType", "DeviceInfo"]])
