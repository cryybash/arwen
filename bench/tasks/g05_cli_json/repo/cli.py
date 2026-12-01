import argparse

from formatter import format_table
from inventory import load_items


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show inventory")
    parser.parse_args(argv)
    print(format_table(load_items()))


if __name__ == "__main__":
    main()
