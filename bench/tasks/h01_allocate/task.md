Create `allocate.py` in the project root containing one public function:

    allocate(total_cents: int, weights: list[int]) -> list[int]

It splits `total_cents` across `weights` proportionally and returns one whole-cent integer per weight.

- The returned list must sum to exactly `total_cents`.
- Each share is its exact proportional amount rounded **down** to a whole cent; the cents left over go to the shares with the **largest fractional parts**. Ties go to the **lower index**.
- Raise `ValueError` if `total_cents` is negative, `weights` is empty, or any weight is `<= 0`.
- The output must be integers, not floats.

Work only in integers: do not compute shares as floats and round them.
Write tests for the edge cases and run them.
