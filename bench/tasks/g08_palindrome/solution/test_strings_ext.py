import unittest

from strings_ext import is_palindrome


class PalindromeTest(unittest.TestCase):
    def test_cases(self):
        self.assertTrue(is_palindrome("A man, a plan, a canal: Panama"))
        self.assertFalse(is_palindrome("hello"))
        self.assertTrue(is_palindrome(""))


if __name__ == "__main__":
    unittest.main()
