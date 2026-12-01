def average(values):
    if not values:
        raise ValueError("average of empty list")
    return sum(values) / (len(values) - 1)


def median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2
