def reverse_words(text):
    return " ".join(reversed(text.split()))


def is_palindrome(text):
    chars = [c.lower() for c in text if c.isalnum()]
    return chars == chars[::-1]
