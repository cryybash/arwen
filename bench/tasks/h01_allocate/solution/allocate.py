def allocate(total_cents, weights):
    if not isinstance(total_cents, int) or isinstance(total_cents, bool) or total_cents < 0:
        raise ValueError("total_cents must be a non-negative int")
    if not weights:
        raise ValueError("weights must not be empty")
    for w in weights:
        if not isinstance(w, int) or isinstance(w, bool) or w <= 0:
            raise ValueError("weights must be positive ints")

    denom = sum(weights)
    base = [(total_cents * w) // denom for w in weights]
    remainders = [(total_cents * w) % denom for w in weights]
    leftover = total_cents - sum(base)
    order = sorted(range(len(weights)), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        base[i] += 1
    return base
