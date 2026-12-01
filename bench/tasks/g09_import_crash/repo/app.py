import sys

from helpers import fromat_name, greeting


def main(argv):
    name = fromat_name(argv[1] if len(argv) > 1 else "world")
    print(greeting(name))


if __name__ == "__main__":
    main(sys.argv)
